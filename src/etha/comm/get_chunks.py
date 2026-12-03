"""Build chunk descriptors from routes."""

import math
from collections.abc import Iterable

import torch
import torch.distributed as dist

from etha.pg_utils import get_or_create_process_group

from .ir import Chunk, M2MMap, Transport
from .utils import chunk_edges, get_slicer_tuples, get_slice_from_multi_index


def _broadcast_group_ranks(m2m: M2MMap) -> set[tuple[int, ...]]:
    """Canonical broadcast-group rank tuples for one direction's ``M2MMap``.

    Each BROADCAST route contributes its complete, sorted membership tuple —
    the same key the process-group cache is indexed by. Sorting the source
    together with the destinations also deduplicates the same process group
    when opposite directions use different broadcast roots.
    """
    groups: set[tuple[int, ...]] = set()
    for route in m2m.routes or []:
        if route.kind == Transport.BROADCAST:
            groups.add(tuple(sorted({route.src.rank} | {dst.rank for dst in route.dsts})))
    return groups


def prewarm_broadcast_groups(m2m_maps: Iterable[M2MMap | None]) -> None:
    """Create every broadcast group across the given maps in one canonical pass.

    ``dist.new_group`` is collective on WORLD, so every rank must issue the same
    sequence of calls. ``m2m_to_chunks`` creates a direction's groups on first
    touch, and the two sides of a pair materialize chunks in opposite direction
    orders (each walks local-send before local-recv), so per-direction
    first-touch creation interleaves the calls differently on the two sides once
    both directions broadcast — silently cross-wiring the communicators. Route
    tables are identical on both sides (merged via ``all_gather_object`` in
    ``get_m2m_map``), so this union-then-sort pass runs identically everywhere
    and turns the later per-direction creations into cache hits.
    """
    groups: set[tuple[int, ...]] = set()
    for m2m in m2m_maps:
        if m2m is not None:
            groups |= _broadcast_group_ranks(m2m)
    for group_ranks in sorted(groups):
        get_or_create_process_group(list(group_ranks))


def _slice_shape(slices: tuple[slice, ...]) -> tuple[int, ...]:
    return tuple(s.stop - s.start for s in slices)


def _local_edges(
    m2m: M2MMap, side: str, rank: int, local_shape: tuple[int, ...], global_shape: tuple[int, ...] | None
) -> list[list[int] | None] | None:
    """Per dim, this rank's local cell edges where ``global_shape`` is cut unevenly; None where it is even.

    FSDP splits a dim its rank count does not divide like ``torch.chunk`` (3 rows on 4
    ranks: 1, 1, 1, 0). Equal slices of each local tensor would then misplace every cell;
    ``chunk_edges`` gives both sides the same global edges, so each cell keeps its rows.
    """
    if global_shape is None or m2m.source_shards is None or m2m.target_shards is None:
        return None
    parts, other = (
        (m2m.source_shards, m2m.target_shards) if side == "source" else (m2m.target_shards, m2m.source_shards)
    )
    index = m2m.source_shard_index if side == "source" else m2m.target_shard_index
    if (index is not None and rank not in index) or len(local_shape) != len(global_shape):
        return None  # not on this side (its placeholder has no part's dims): no route reads its tensor
    edges: list[list[int] | None] = []
    for dim, size in enumerate(global_shape):
        n = parts[dim] if dim < len(parts) else 1
        o = other[dim] if dim < len(other) else 1
        per = math.lcm(n, o) // n
        if size % (n * per) == 0:
            edges.append(None)
            continue
        if n == 1:
            part = 0  # this side does not cut the dim; only the other side's boundaries make it uneven
        elif index is None:
            raise ValueError(f"dim {dim} of size {size} is cut unevenly by a nested or strided split")
        else:
            part = index[rank][dim] if dim < len(index[rank]) else 0
        cells = chunk_edges(size, n, o)[part * per : (part + 1) * per + 1]
        if cells[-1] - cells[0] != local_shape[dim]:
            raise ValueError(
                f"local size {local_shape[dim]} along dim {dim} is not part {part} of {n} torch.chunk parts of {size}"
            )
        edges.append([edge - cells[0] for edge in cells])
    return edges


def m2m_to_chunks(
    m2m: M2MMap,
    rank: int,
    source_tensor: torch.Tensor | None = None,
    target_tensor: torch.Tensor | None = None,
    transfer_dtype: torch.dtype | None = None,
    source_partial_groups: list[tuple[dist.ProcessGroup, str]] | None = None,
    global_shape: tuple[int, ...] | None = None,
) -> list[Chunk]:
    """Materialize an ``M2MMap`` (topology) onto local tensors into chunks.

    ``global_shape`` is the logical tensor's shape. Pass it when a side cuts a dim
    unevenly; without it every dim is assumed to split into equal parts.
    Cells left empty by an uneven split produce no chunk on any rank.
    """
    routes = m2m.routes
    if not routes:
        return []
    source_num_slicers = m2m.source_num_slicers
    target_num_slicers = m2m.target_num_slicers
    source_tensor_shape = source_tensor.shape if source_tensor is not None else None
    target_tensor_shape = target_tensor.shape if target_tensor is not None else None
    source_slicer_tuples = None
    source_num_slicers_extended = None
    if source_tensor_shape is not None:
        source_num_slicers_extended = (source_num_slicers + [1] * len(source_tensor_shape))[: len(source_tensor_shape)]
        source_slicer_tuples = get_slicer_tuples(
            source_tensor_shape,
            source_num_slicers_extended,
            _local_edges(m2m, "source", rank, source_tensor_shape, global_shape),
        )
    target_slicer_tuples = None
    target_num_slicers_extended = None
    if target_tensor_shape is not None:
        target_num_slicers_extended = (target_num_slicers + [1] * len(target_tensor_shape))[: len(target_tensor_shape)]
        target_slicer_tuples = get_slicer_tuples(
            target_tensor_shape,
            target_num_slicers_extended,
            _local_edges(m2m, "target", rank, target_tensor_shape, global_shape),
        )
    for group_ranks in sorted(_broadcast_group_ranks(m2m)):
        get_or_create_process_group(list(group_ranks))

    chunks: list[Chunk] = []
    for route in routes:
        src_rank = route.src.rank
        src_idx = route.src.cell
        transport = route.kind
        dst_ranks: tuple[int, ...] = tuple(sorted({d.rank for d in route.dsts}))
        src_slice_tuples: tuple[slice, ...] = ()
        if src_rank == rank:
            if source_slicer_tuples is not None and source_num_slicers_extended is not None:
                src_slice_tuples = get_slice_from_multi_index(
                    src_idx, source_num_slicers_extended, source_slicer_tuples
                )
                if 0 in _slice_shape(src_slice_tuples):
                    # An empty cell of an uneven split: every rank on this route sees it empty.
                    continue

            # Colocated refinement: a P2P route whose only destination is this
            # rank itself needs no wire op — the LOCAL chunk emitted below covers
            # it in-process, and an isend to self would never match.
            self_p2p = transport == Transport.P2P and dst_ranks == (rank,)
            if source_tensor is not None and not (self_p2p and target_tensor is not None):
                chunks.append(
                    Chunk(
                        chunk_shape=_slice_shape(src_slice_tuples),
                        transport=transport,
                        is_source=True,
                        is_target=False,
                        src_rank=rank,
                        src_idx=src_idx,
                        dst_ranks=dst_ranks,
                        src_slice=src_slice_tuples,
                        tensor=source_tensor,
                        transfer_dtype=transfer_dtype,
                        source_partial_groups=source_partial_groups,
                    )
                )
                source_chunk = chunks[-1]
        for dst in route.dsts:
            dst_rank = dst.rank
            dst_idx = dst.cell
            if dst_rank != rank:
                continue
            dst_slice_tuples: tuple[slice, ...] = ()
            if target_slicer_tuples is not None and target_num_slicers_extended is not None:
                dst_slice_tuples = get_slice_from_multi_index(
                    dst_idx, target_num_slicers_extended, target_slicer_tuples
                )
                if 0 in _slice_shape(dst_slice_tuples):
                    continue
            if src_rank == rank and source_tensor is not None and target_tensor is not None:
                if source_partial_groups and not self_p2p:
                    # Write the local target from the broadcast's reduced buffer.
                    # A separate LOCAL chunk would read unreduced values or
                    # issue an extra all_reduce without matching peer calls.
                    source_chunk.is_target = True
                    source_chunk.src_tensor = source_tensor
                    source_chunk.tensor = target_tensor
                    source_chunk.dst_idx = dst_idx
                    source_chunk.dst_slice = dst_slice_tuples
                    continue
                # dst landed on the source rank: read source, write target locally.
                # Colocated meshes make this the common case — the source and
                # target are two different tensors on the same rank, so the chunk
                # carries both (src_tensor); single-tensor self-copy keeps
                # src_tensor=None and reads/writes ``tensor``.
                chunks.append(
                    Chunk(
                        chunk_shape=_slice_shape(dst_slice_tuples),
                        transport=Transport.LOCAL,
                        is_source=True,
                        is_target=True,
                        src_rank=src_rank,
                        src_idx=src_idx,
                        dst_ranks=dst_ranks,
                        dst_idx=dst_idx,
                        src_slice=src_slice_tuples,
                        dst_slice=dst_slice_tuples,
                        tensor=target_tensor,
                        src_tensor=source_tensor,
                        source_partial_groups=source_partial_groups if self_p2p else None,
                        transfer_dtype=transfer_dtype,
                    )
                )
            elif target_tensor is not None:
                chunks.append(
                    Chunk(
                        chunk_shape=_slice_shape(dst_slice_tuples),
                        transport=transport,
                        is_source=False,
                        is_target=True,
                        src_rank=src_rank,
                        src_idx=src_idx,
                        dst_ranks=dst_ranks,
                        dst_idx=dst_idx,
                        dst_slice=dst_slice_tuples,
                        tensor=target_tensor,
                        transfer_dtype=transfer_dtype,
                    )
                )
    return chunks
