"""Uneven ``torch.chunk`` splits, as FSDP makes them, transfer row-exact."""

import os
import math
import socket

import torch
import pytest
import torch.distributed as dist
from torch.distributed._tensor import Shard, Replicate, DeviceMesh, distribute_tensor

import etha.tensor_bus.agent as agent_module
from etha.comm import bucket_comm, get_m2m_map, m2m_to_chunks, chunk_to_bucket_ops
from etha.comm.ir import Route, M2MMap, Endpoint, Transport
from etha.comm.utils import chunk_edges

# Three rows on four ranks is 1, 1, 1, 0; one row is 1, 0, 0, 0. The even (8, 2) rides along
# in the same buckets, after the uneven ones, so a misplaced cell would shift its bytes too.
SHAPES = [(3, 8), (1, 8), (5, 4), (8, 2)]


def _transfer(rank, world, source_shape, source_specs, target_shape, target_specs, shapes=SHAPES):
    dist.init_process_group("gloo", rank=rank, world_size=world)
    n_source = math.prod(source_shape)
    source_mesh = DeviceMesh("cpu", torch.arange(n_source).view(source_shape))
    target_mesh = DeviceMesh("cpu", torch.arange(n_source, world).view(target_shape))
    m2m = get_m2m_map(
        source_mesh=source_mesh,
        source_placements=source_specs,
        target_mesh=target_mesh,
        target_placements=target_specs,
        group=dist.group.WORLD,
    )
    chunks, received, expected = [], [], []
    for i, shape in enumerate(shapes):
        full = torch.arange(math.prod(shape), dtype=torch.float32).view(shape) + 100 * i
        source = distribute_tensor(full, source_mesh, source_specs).to_local()
        target = distribute_tensor(torch.full(shape, -1.0), target_mesh, target_specs).to_local()
        expected.append(distribute_tensor(full, target_mesh, target_specs).to_local())
        received.append(target)
        chunks += m2m_to_chunks(m2m, rank=rank, source_tensor=source, target_tensor=target, global_shape=shape)
    bucket_comm(buckets=chunk_to_bucket_ops(chunks=chunks, bucket_size=64))
    if rank >= n_source:
        for shape, got, want in zip(shapes, received, expected, strict=True):
            assert torch.equal(got, want), f"{shape}: got {got.tolist()}, want {want.tolist()}"
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "source_shape, source_specs, target_shape, target_specs",
    [
        ((4,), [Shard(0)], (1,), [Replicate()]),  # FSDP to a replicated engine parameter
        ((2, 2), [Replicate(), Shard(0)], (2,), [Replicate()]),  # HSDP: two replicas of a 2-way split
        ((1,), [Replicate()], (4,), [Shard(0)]),  # the reverse direction: an uneven target
        ((4,), [Shard(0)], (2,), [Shard(1)]),  # uneven rows, even column-parallel target
    ],
)
def test_uneven_split_transfers_every_row(source_shape, source_specs, target_shape, target_specs):
    world = math.prod(source_shape) + math.prod(target_shape)
    _spawn(_transfer, world, source_shape, source_specs, target_shape, target_specs)


def _spawn(fn, world, *args):
    os.environ["MASTER_ADDR"] = "localhost"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        os.environ["MASTER_PORT"] = str(s.getsockname()[1])
    torch.multiprocessing.spawn(fn, args=(world, *args), nprocs=world, join=True)


def test_chunk_edges():
    assert chunk_edges(12, 4, 6) == list(range(13))
    assert chunk_edges(3, 4, 1) == [0, 1, 2, 3, 3]
    assert chunk_edges(5, 4, 1) == [0, 2, 4, 5, 5]
    assert chunk_edges(1, 4, 2) == [0, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="crossing boundaries"):
        chunk_edges(10, 4, 2)  # parts [0, 3, 6, 9, 10] against [0, 5, 10]


def test_crossing_boundaries_refuse_to_slice():
    m2m = M2MMap(
        routes=[Route(src=Endpoint(rank=0, cell=(0,)), dsts=(Endpoint(rank=4, cell=(0,)),), kind=Transport.P2P)],
        source_num_slicers=[1],
        target_num_slicers=[2],
        source_shards=[4],
        target_shards=[2],
        source_shard_index={r: (r,) for r in range(4)},
        target_shard_index={4: (0,), 5: (1,)},
    )
    with pytest.raises(ValueError, match="crossing boundaries"):
        m2m_to_chunks(m2m, rank=0, source_tensor=torch.zeros(3, 4), global_shape=(10, 4))
    # At the agent it is recorded, not raised: _agree_on_registration rejects it on every rank at once.
    errors = []
    assert agent_module._chunks(m2m, errors, "t0", rank=0, source_tensor=torch.zeros(3, 4), global_shape=(10, 4)) == []
    assert len(errors) == 1 and "crossing boundaries" in errors[0]


def _global_shapes(rank, world):
    dist.init_process_group("gloo", rank=rank, world_size=world)
    local = [torch.zeros(1 if rank < 3 else 0, 8)]  # 3 rows on 4 ranks
    by_index = agent_module._side_global_shapes(local, dist.group.WORLD, [4], {r: (r,) for r in range(4)})
    without_index = agent_module._side_global_shapes(local, dist.group.WORLD, [4], None)
    assert by_index == [(3, 8)], by_index
    # A nested or strided split has no part index: unequal local sizes must not be read as even.
    assert without_index == [None], without_index
    dist.destroy_process_group()


def test_uneven_split_without_part_index_is_refused_not_guessed():
    _spawn(_global_shapes, 4)
    with pytest.raises(agent_module._InvalidRegistrationError, match="nested or strided"):
        agent_module._chunk_global_shape("t", None, True, (3, 8), False)


def _nested_source(rank, world):
    # Codex's case: a nested split on dim 0 has no part index, and only the target cuts dim 1 (3 columns
    # into 2, 1). The source does not cut dim 1 at all, so it needs no index to slice it.
    _transfer(rank, world, (2, 2), [Shard(0), Shard(0)], (2,), [Shard(1)], shapes=[(8, 3), (8, 4)])


def test_dim_the_side_does_not_cut_needs_no_part_index():
    _spawn(_nested_source, 6)


def _one_rank_fails(rank, world):
    dist.init_process_group("gloo", rank=rank, world_size=world)
    with pytest.raises(agent_module._InvalidRegistrationError, match="rank 0 cannot slice"):
        agent_module._agree_on_registration(["rank 0 cannot slice"] if rank == 0 else [], dist.group.WORLD)
    agent_module._agree_on_registration([], dist.group.WORLD)  # nothing recorded: every rank proceeds
    dist.destroy_process_group()


def test_one_ranks_slicing_failure_rejects_the_registration_on_all_ranks():
    _spawn(_one_rank_fails, 4)
