# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P1-P4 as numbers, on the CPU pod: scheduler-thread cost per step and per finish.

Every claim in the perf section of the PR report is currently static and
labelled UNMEASURED. These four are measurable without a GPU, because all four
are work the scheduler thread does: piece/plan construction, pool lookups, the
per-step allocations, and the finish path. Only demotion p99 (P6) needs real DMA.
"""

import time

import pytest

from vllm.v1.simple_kv_offload import tiered as tiered_mod

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _init_hash():
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)


def _pcts(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    s = sorted(xs)
    return s[len(s) // 2], s[min(len(s) - 1, int(len(s) * 0.9))]


def test_the_scheduler_thread_cost_per_step_and_per_finish(monkeypatch):
    counts = {"piece": 0, "plan": 0, "lookup": 0}
    orig_piece, orig_plan = tiered_mod._Piece, tiered_mod._Plan

    def piece(*a, **k):
        counts["piece"] += 1
        return orig_piece(*a, **k)

    def plan(*a, **k):
        counts["plan"] += 1
        return orig_plan(*a, **k)

    monkeypatch.setattr(tiered_mod, "_Piece", piece)
    monkeypatch.setattr(tiered_mod, "_Plan", plan)

    from tests.v1.core.hybrid_checkpoint.test_tiered_cpu_tier import (
        make_engine,
        manager,
    )

    from .test_score_branches import _policy  # noqa: F401  (fixture parity)

    engine = make_engine(False, 64, num_blocks=90, num_cpu_blocks=400)
    tier = manager(engine)
    cpu = tier.cpu_block_pool.cached_block_hash_to_block
    orig_get = cpu.get_one_block

    def get_one_block(*a, **k):
        counts["lookup"] += 1
        return orig_get(*a, **k)

    monkeypatch.setattr(cpu, "get_one_block", get_one_block)

    step_ns, finish_ns = [], []
    real_step = engine.step

    def step():
        t0 = time.perf_counter_ns()
        out = real_step()
        step_ns.append(time.perf_counter_ns() - t0)
        return out

    monkeypatch.setattr(engine, "step", step)

    real_finish = engine.scheduler.finish_requests
    stores_with_load_in_flight = [0]

    def finish(*a, **k):
        t0 = time.perf_counter_ns()
        try:
            return real_finish(*a, **k)
        finally:
            finish_ns.append(time.perf_counter_ns() - t0)

    monkeypatch.setattr(engine.scheduler, "finish_requests", finish)

    real_build = tier.build_connector_meta

    def build(*a, **k):
        out = real_build(*a, **k)
        # P6, structurally: a store issued while a load is still in flight is a
        # demotion queued behind a restore -- the exposure the drain order guards.
        try:
            if getattr(out, "store_event", None) is not None and tier._load_events:
                stores_with_load_in_flight[0] += 1
        except Exception:
            pass
        return out

    monkeypatch.setattr(tier, "build_connector_meta", build)

    for turn in range(3):
        for s in range(6):
            rid = f"r{s}t{turn}"
            engine.add(rid, [s] * (200 + 40 * turn), 17)
            engine.run(rid)

    s50, s90 = _pcts([float(x) for x in step_ns])
    print(
        f"\nP1/P2 pieces={counts['piece']} plans={counts['plan']} "
        f"pool_lookups={counts['lookup']} steps={len(step_ns)}"
    )
    print(
        f"P3 step_ns p50={s50 / 1e6:.3f} ms p90={s90 / 1e6:.3f} ms "
        f"(scheduler thread, CPU pod)"
    )
    f50, f90 = _pcts([float(x) for x in finish_ns])
    print(
        f"P4 finishes={len(finish_ns)} "
        f"finish_ns p50={f50 / 1e6:.3f} ms p90={f90 / 1e6:.3f} ms"
    )
    print(f"P6 stores_issued_with_load_in_flight={stores_with_load_in_flight[0]}")
    assert step_ns, "no steps ran"
