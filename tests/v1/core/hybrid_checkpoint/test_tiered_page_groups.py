# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TieredCPUOffloadConnector with two groups cached block by block (attention
pages and a sparse-attention indexer's compressed keys), without exact-end
states: a session that comes back from RAM brings both groups' blocks, so the
request reads rows that were written. The device follows every page block's
rows on both tiers and checks them at each admission."""

import random

import pytest

from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.simple_kv_offload.tiered import TieredCPUOffloadScheduler

from .spec_device import Device, Engine
from .utils import make_hybrid_scheduler, prompt, tiered_cpu_connector

pytestmark = pytest.mark.cpu_test

BLOCK = 64
HASH_BLOCK_SIZES = [BLOCK, BLOCK // 4]
# Hybrid (two Mamba groups, as the other tiered tests) and attention only.
MAMBA_GROUPS = [2, 0]


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def make_engine(
    hash_block_size: int,
    *,
    num_mamba_groups: int = 2,
    indexer_keys: bool = True,
    num_blocks: int = 120,
    num_cpu_blocks: int | None = 600,
    ram_eviction: str = "lru",
    spill: str = "walk",
    restore_chunk_blocks: int = 0,
    async_scheduling: bool = False,
) -> Engine:
    """The tiered connector with a RAM pool of `num_cpu_blocks`, or (None) no
    connector."""
    scheduler = make_hybrid_scheduler(
        block_size=BLOCK,
        num_blocks=num_blocks,
        max_num_batched_tokens=256,
        ring=0,
        hash_block_size=hash_block_size,
        prefix_match_unit=None if hash_block_size == BLOCK else hash_block_size,
        async_scheduling=async_scheduling,
        num_mamba_groups=num_mamba_groups,
        indexer_keys=indexer_keys,
        kv_transfer_config=(
            None
            if num_cpu_blocks is None
            else tiered_cpu_connector(
                num_cpu_blocks,
                ram_eviction,
                spill=spill,
                restore_chunk_blocks=restore_chunk_blocks,
            )
        ),
    )
    device = Device(
        scheduler,
        num_drafts=0,
        truncate=False,
        accept=lambda request_id, start: 0,
        track_pages=True,
    )
    return Engine(scheduler, device, async_scheduling)


def manager(engine: Engine) -> TieredCPUOffloadScheduler:
    connector = engine.scheduler.connector
    assert connector is not None
    manager = connector.scheduler_manager  # type: ignore[attr-defined]
    assert isinstance(manager, TieredCPUOffloadScheduler)
    return manager


def assert_rows_read_were_written(engine: Engine) -> None:
    device = engine.device
    assert not device.violations, device.violations[:5]
    assert device.counts["page_reads"] > 0


def rotate(
    engine: Engine, *, seed: int = 5, sessions: int = 6, turns: int = 3
) -> list[int]:
    """Sessions one after another, `turns` turns each; returns the computed
    tokens every later turn was admitted with."""
    rng = random.Random(seed)
    tokens = {s: prompt(s, rng.randrange(1000, 1400)) for s in range(sessions)}
    resumed = []
    for turn in range(turns):
        for s in range(sessions):
            request_id = f"r{s}t{turn}"
            engine.add(request_id, tokens[s], rng.choice((17, 90)))
            engine.run(request_id)
            if turn:
                resumed.append(engine.admissions[request_id][-1])
            tokens[s] = list(engine.requests[request_id].all_token_ids) + prompt(
                2000 + 10 * s + turn, rng.randrange(10, 90)
            )
    return resumed


def rotate_shared(
    engine: Engine, *, seed: int = 3, sessions: int = 6, turns: int = 3
) -> list[int]:
    """`rotate`, the sessions opening with the same 640 tokens: those stay on
    the GPU, so a return finds its point split across the tiers and takes the
    restore path instead of the return lane."""
    rng = random.Random(seed)
    head = prompt(999, 640)
    tokens = {s: head + prompt(s, rng.randrange(500, 800)) for s in range(sessions)}
    resumed = []
    for turn in range(turns):
        for s in range(sessions):
            request_id = f"r{s}t{turn}"
            engine.add(request_id, tokens[s], rng.choice((17, 90)))
            engine.run(request_id)
            if turn:
                resumed.append(engine.admissions[request_id][-1])
            tokens[s] = list(engine.requests[request_id].all_token_ids) + prompt(
                2000 + 10 * s + turn, rng.randrange(10, 90)
            )
    return resumed


def visit(
    engine: Engine, *, seed: int = 11, sessions: int = 8, visits: int = 36
) -> list[int]:
    """Sessions that come back in no fixed order, so that a tier too small
    for all of them still holds some; returns the computed tokens every
    return was admitted with."""
    rng = random.Random(seed)
    tokens: dict[int, list[int]] = {}
    resumed = []
    for i in range(visits):
        s = rng.randrange(sessions)
        request_id = f"v{i}s{s}"
        returning = s in tokens
        if not returning:
            tokens[s] = prompt(s, rng.randrange(1000, 1400))
        engine.add(request_id, tokens[s], rng.choice((17, 90)))
        engine.run(request_id)
        if returning:
            resumed.append(engine.admissions[request_id][-1])
        tokens[s] = list(engine.requests[request_id].all_token_ids) + prompt(
            3000 + i, rng.randrange(10, 90)
        )
    return resumed


def test_every_group_cached_block_by_block_is_a_page_group():
    engine = make_engine(BLOCK)
    tier = manager(engine)
    managers = engine.scheduler.kv_cache_manager.coordinator.single_type_managers
    pages = [g for g, m in enumerate(managers) if type(m) is FullAttentionManager]
    assert len(pages) == 2
    assert tier.page_gids == pages and tier.page_gids[0] == tier.fa_gidx
    assert not set(tier.page_gids) & set(tier.mamba_gids)


@pytest.mark.parametrize("spill", ["walk", "inline"])
@pytest.mark.parametrize("num_mamba_groups", MAMBA_GROUPS)
@pytest.mark.parametrize("hash_block_size", HASH_BLOCK_SIZES)
def test_sessions_come_back_from_ram_with_both_page_groups(
    hash_block_size: int, num_mamba_groups: int, spill: str
):
    """Six sessions rotate through a GPU pool that holds about two: each
    later turn resumes where it would on a GPU that keeps every session, on
    rows of both page groups that RAM gave back."""
    engine = make_engine(
        hash_block_size, num_mamba_groups=num_mamba_groups, spill=spill
    )
    resumed = rotate(engine)
    assert_rows_read_were_written(engine)
    tier = manager(engine)
    assert tier.lazy_spill_stats.unspilled_evicted_blocks == 0
    stats = tier.restore_stats
    assert stats.completed + stats.lane_lands > 0, stats
    roomy = make_engine(
        hash_block_size,
        num_mamba_groups=num_mamba_groups,
        num_blocks=3000,
        num_cpu_blocks=None,
    )
    expected = rotate(roomy)
    assert_rows_read_were_written(roomy)
    assert resumed == expected, (resumed, expected)
    assert all(r > 0 for r in resumed)


@pytest.mark.parametrize("num_mamba_groups", MAMBA_GROUPS)
def test_a_session_resumes_inside_a_block_with_both_groups_partial_pages(
    num_mamba_groups: int,
):
    """Hashing finer than the block: a turn resumes inside a block, on the
    partial page of each page group. (Without a Mamba group vLLM's hits end
    on blocks, whatever the hash unit.)"""
    engine = make_engine(BLOCK // 4, num_mamba_groups=num_mamba_groups)
    resumed = rotate(engine)
    assert_rows_read_were_written(engine)
    assert all(resumed), resumed
    if num_mamba_groups:
        assert any(r % BLOCK for r in resumed), resumed
    else:
        assert not any(r % BLOCK for r in resumed), resumed


@pytest.mark.parametrize("spill", ["walk", "inline"])
@pytest.mark.parametrize("ram_eviction", ["lru", "gdsf"])
@pytest.mark.parametrize("num_mamba_groups", MAMBA_GROUPS)
def test_ram_under_pressure_never_gives_back_half_a_session(
    num_mamba_groups: int, ram_eviction: str, spill: str
):
    """A RAM pool too small for every session: whatever it evicts, a turn
    resumes only where both page groups' blocks are back."""
    engine = make_engine(
        BLOCK // 4,
        num_mamba_groups=num_mamba_groups,
        num_cpu_blocks=160,
        ram_eviction=ram_eviction,
        spill=spill,
    )
    resumed = visit(engine)
    assert_rows_read_were_written(engine)
    tier = manager(engine)
    assert tier.lazy_spill_stats.cpu_evicted_blocks > 0
    stats = tier.restore_stats
    assert stats.completed + stats.lane_lands > 0, stats
    assert any(resumed)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_concurrent_resumes_read_only_written_rows(async_scheduling: bool):
    """Sessions that overflow the GPU pool resume at once, some split across
    the tiers."""
    engine = make_engine(BLOCK // 4, async_scheduling=async_scheduling)
    tokens = {}
    for s in range(6):
        engine.add(f"a{s}", prompt(100 + s, 1200), 17 if s % 2 else 40)
        engine.run(f"a{s}")
        tokens[s] = list(engine.requests[f"a{s}"].all_token_ids) + prompt(400 + s, 40)
    resumed = []
    for s in (3, 1, 4, 0, 5, 2):
        engine.add(f"b{s}", tokens[s], 17)
        resumed.append(f"b{s}")
    engine.run(*resumed)
    assert_rows_read_were_written(engine)
    assert all(engine.admissions[rid][-1] > 0 for rid in resumed)


@pytest.mark.parametrize("spill", ["walk", "inline"])
@pytest.mark.parametrize("num_mamba_groups", MAMBA_GROUPS)
def test_restores_split_across_the_tiers_load_both_page_groups(
    num_mamba_groups: int, spill: str
):
    """A point whose first blocks the GPU still holds is restored, not sent
    down the return lane: the restore loads the rest of both page groups."""
    engine = make_engine(BLOCK // 4, num_mamba_groups=num_mamba_groups, spill=spill)
    resumed = rotate_shared(engine)
    assert_rows_read_were_written(engine)
    stats = manager(engine).restore_stats
    assert stats.completed > 0 and not stats.lane_sent, stats
    assert min(resumed) > 640, resumed
    if num_mamba_groups:
        assert any(r % BLOCK for r in resumed), resumed


def test_chunked_restores_load_both_page_groups():
    """Chunks of an odd number of blocks split a block's two page groups
    between loads: the request still starts on every row of both. (Inline
    spills: with the walk this harness never lacks the room to restore
    whole.)"""
    engine = make_engine(BLOCK // 4, spill="inline", restore_chunk_blocks=7)
    resumed = rotate_shared(engine)
    assert_rows_read_were_written(engine)
    stats = manager(engine).restore_stats
    assert stats.chunked > 0 and stats.chunks > stats.chunked, stats
    assert not stats.chunked_aborted, stats
    assert min(resumed) > 640, resumed


def test_one_page_group_plans_as_before():
    """Without the second group the chain is the attention pages alone."""
    engine = make_engine(BLOCK // 4, indexer_keys=False)
    tier = manager(engine)
    assert tier.page_gids == [tier.fa_gidx]
    resumed = rotate(engine)
    assert_rows_read_were_written(engine)
    assert all(r > 0 for r in resumed)
