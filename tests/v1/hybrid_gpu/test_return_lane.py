# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G4.1 (plan v13): a returning turn served by the CPU tier is an **async
external hit**, not restore-then-hit.

Today `_lookup` never returns one -- its own docstring says "Never an
external hit: (None, False) while a restore for the request is pending or the
request waits behind one". A return is therefore restore, acknowledge,
re-look-up, admit, with the request waiting in `self.waiting` where it also
inherits the head rule: ~16 passes at ~1.4 s each is under three restores a
minute, which is the admission gap the audit traced the whole fork to.

The lane: `get_num_new_matched_tokens` returns `(hit_length, True)` when the
CPU tier serves the session's deepest resume point, the scheduler allocates
the destination blocks, the loads run in parallel bounded by
`max_num_inflight_kv_loads`, and the keys and hybrid units are adopted on load
completion. A returning turn then never enters `self.waiting`, no pins or
claims are held before admission, and its hit is the session's exact end.

These tests are written first, as the plan requires: they fail against the
restore-then-hit path and are the work list for G4.1.
"""

import pytest

from .checks import delta
from .engine import EngineSpec
from .workloads import Session, drive

_AGENTS = 8
_SECONDS = 40.0

SPECS = [
    EngineSpec(
        family=family,
        connector="tiered",
        ram_eviction="gdsf",
        async_scheduling=True,
        gpu_blocks=96,
        ram_blocks=384,
        tp=tp,
    )
    for tp in (1, 2)
    for family in ("gdn_fat", "dense")
]


def _run(engine, spec: EngineSpec):
    probe, llm = engine.probe, engine.llm
    sessions = [
        Session.start(
            seed=400 + i,
            vocab_size=spec.model.vocab_size,
            block_size=probe.block_size,
            num_blocks=4,
            unit=probe.hash_block_size,
        )
        for i in range(_AGENTS)
    ]
    before = probe.counters()
    turns = drive(
        llm,
        sessions,
        seconds=_SECONDS,
        turn_blocks=1,
        resume_unit=probe.resume_unit,
        user_every=5,
        max_blocks=24,
    )
    return probe, delta(before, probe.counters()), turns


@pytest.mark.parametrize("engine", SPECS, indirect=True, ids=lambda s: s.id)
def test_a_return_is_never_held_behind_a_restore(engine, record_property):
    probe, changed, turns = _run(engine, engine.spec)
    for name, value in sorted(changed.items()):
        record_property(name, value)
    record_property("turns", len(turns))
    short = [t for t in turns if t.short_by > 0]
    record_property("short_resumes", len(short))

    # A return the lane serves is a hit the scheduler allocates for: it is
    # admitted in the pass its copy lands, never in `self.waiting` for room,
    # for the head, or behind another restore. Measured on the lane's own
    # requests -- the restores that remain serve the resumes the lane cannot
    # take (a point the GPU still holds in part, a window tail), and they are
    # what G5 counts.
    assert changed.get("restore.lane_hits", 0) > 0, changed
    assert changed.get("restore.lane_lands", 0) > 0, changed
    # A copy that lands after the pass has already been built is admitted in
    # the next one; beyond that only queueing for room explains a step or two,
    # and never four.
    lands = changed.get("restore.lane_lands", 0)
    over = changed.get("restore.lane_admit_over_1", 0)
    assert changed.get("restore.lane_admit_over_4", 0) == 0, changed
    assert over <= max(1, lands // 100), (over, lands, changed)
    # And its hit is the session's exact end, which is what the lane is for.
    assert not short, (
        f"{len(short)} of {len(turns)} turns resumed short of their session's "
        "last prompt end (session, floor, resumed): "
        f"{[(t.session, t.floor, t.result.num_cached_tokens) for t in short[:8]]}"
    )


@pytest.mark.parametrize("engine", SPECS, indirect=True, ids=lambda s: s.id)
def test_returns_load_side_by_side(engine, record_property):
    probe, changed, turns = _run(engine, engine.spec)
    peaks = probe.peaks()
    for name, value in sorted(peaks.items()):
        record_property(name, value)
    record_property("turns", len(turns))
    # The async path allocates for several returns at once: the lane is not a
    # queue of one (which is what a restore that insists on room becomes).
    assert peaks.get("concurrent_restores_max", 0) >= 2, peaks
