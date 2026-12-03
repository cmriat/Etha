"""Helper functions for communication operations.

Pure utility functions with no side effects.
"""

import math
import itertools

import torch

__all__ = [
    "chunk_edges",
    "get_slicer_tuples",
    "get_slice_from_multi_index",
    "enumerate_partial_subgroup_ranks",
]


def enumerate_partial_subgroup_ranks(
    mesh_tensor: torch.Tensor,
    mesh_dim_idx: int,
) -> list[list[int]]:
    """Sub-group rank lists, one per slice through ``mesh_dim_idx``.

    Each sub-group is the set of ranks that share all coordinates except along
    ``mesh_dim_idx`` — i.e., the ranks that contribute to one all-reduce when
    collapsing a ``Partial`` dim to ``Replicate``.
    """
    ndim = mesh_tensor.dim()
    if not 0 <= mesh_dim_idx < ndim:
        raise ValueError(f"mesh_dim_idx must be in [0, {ndim}), got {mesh_dim_idx}")
    other_dims = [d for d in range(ndim) if d != mesh_dim_idx]
    other_sizes = [mesh_tensor.shape[d] for d in other_dims]
    sub_groups: list[list[int]] = []
    for other_coords in itertools.product(*[range(s) for s in other_sizes]):
        slicer: list = [slice(None)] * ndim
        for di, ci in zip(other_dims, other_coords, strict=False):
            slicer[di] = ci
        sub_groups.append(mesh_tensor[tuple(slicer)].flatten().tolist())
    return sub_groups


def get_slicer_tuples(
    tensor_shape: torch.Size, source_num_slicers: list[int], edges: list[list[int] | None] | None = None
) -> list[tuple[slice, ...]]:
    """Pre-compute all slice tuples for a tensor partitioned by num_slicers.

    Args:
        tensor_shape: Shape of the tensor to slice
        source_num_slicers: Number of slices per dimension
        edges: Per dimension, the local cell edges (``num_slicers + 1`` offsets) of a
            dim cut unevenly, or None to cut it into equal slices

    Returns:
        List of slice tuples, one for each chunk
    """
    slicers_per_dim = []
    for dim, num_slices in enumerate(source_num_slicers):
        dim_edges = edges[dim] if edges is not None else None
        if dim_edges is None:
            slice_size = tensor_shape[dim] // num_slices
            dim_edges = [i * slice_size for i in range(num_slices + 1)]
        slicers_per_dim.append([slice(dim_edges[i], dim_edges[i + 1]) for i in range(num_slices)])

    return list(itertools.product(*slicers_per_dim))


def chunk_edges(size: int, parts: int, other_parts: int) -> list[int]:
    """Global cell edges along a dim two sides cut into ``parts`` and ``other_parts`` ``torch.chunk`` parts.

    The cells are the ``lcm(parts, other_parts)`` grid the M2M routes address. A size both
    part counts divide gives equal cells; otherwise each side's part boundaries
    (``torch.chunk`` puts part ``i`` at ``min(i * ceil(size / n), size)``) are pinned at
    their cells and the cells between them take the boundary to their left, so some are
    empty. Raises when the two sides' boundaries cross, which no grid cell can express.
    """
    cells = math.lcm(parts, other_parts)
    if size % cells == 0:
        return [g * size // cells for g in range(cells + 1)]
    pinned: dict[int, int] = {}
    for n in (parts, other_parts):
        step, per = -(-size // n), cells // n
        for i in range(n + 1):
            edge = min(i * step, size)
            if pinned.setdefault(i * per, edge) != edge:
                raise ValueError(_crossing(size, parts, other_parts))
    edges = []
    for g in range(cells + 1):
        edges.append(pinned.get(g, edges[-1] if edges else 0))
    if any(b < a for a, b in itertools.pairwise(edges)):
        raise ValueError(_crossing(size, parts, other_parts))
    return edges


def _crossing(size: int, parts: int, other_parts: int) -> str:
    return (
        f"a dim of size {size} cut into {parts} and {other_parts} torch.chunk parts has crossing boundaries, "
        "which the shape-independent M2M grid cannot express; choose part counts whose boundaries nest"
    )


def get_slice_from_multi_index(
    source_idx: tuple, source_num_slicers: list[int], slicer_tuples: list[tuple[slice, ...]]
) -> tuple[slice, ...]:
    """Convert multi-dimensional index to linear index and return corresponding slice tuple.

    Args:
        source_idx: Multi-dimensional index (e.g., (0, 1))
        source_num_slicers: Number of slices per dimension
        slicer_tuples: Pre-computed slice tuples from get_slicer_tuples()

    Returns:
        Slice tuple for the given index
    """
    linear_idx = 0
    multiplier = 1
    for i in reversed(range(len(source_idx))):
        linear_idx += source_idx[i] * multiplier
        multiplier *= source_num_slicers[i]
    return slicer_tuples[linear_idx]
