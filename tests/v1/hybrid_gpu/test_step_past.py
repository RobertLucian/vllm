# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The waiting loop steps past a head it cannot schedule (plan v13, G0.5).

Eight agents run on a GPU pool far smaller than their sessions, so allocations
keep waiting on copies while new ones arrive -- the third of the loop's own
stop rules, and the only one where stepping past can starve the head, since
what it waits for is room another request could take.

Before the step-past, the pass ended at that head and every agent behind it
waited with it. The assertion here is that the loop goes on (the run is not
one request at a time) without paying for it: no block leaves uncopied, every
turn finishes, and none resumes short of its session's last prompt end. The
head-starvation bound itself is a scheduling property with a synthetic queue:
`tests/v1/core/test_step_past.py` covers it.
"""

import pytest

from .checks import delta
from .engine import EngineSpec
from .workloads import Session, drive

SPECS = [
    EngineSpec(
        family="gdn_fat",
        connector="tiered",
        ram_eviction="gdsf",
        async_scheduling=True,
        gpu_blocks=96,
        ram_blocks=384,
        tp=tp,
    )
    for tp in (1, 2)
]

_AGENTS = 8
_SECONDS = 40.0


@pytest.mark.parametrize("engine", SPECS, indirect=True, ids=lambda s: s.id)
def test_agents_behind_a_refused_head_still_run(engine, record_property):
    probe, llm, spec = engine.probe, engine.llm, engine.spec
    sessions = [
        Session.start(
            seed=100 + i,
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
    changed = delta(before, probe.counters())
    short = [t for t in turns if t.short_by > 0]
    record_property("turns", len(turns))
    record_property("short_resumes", len(short))
    for name, value in sorted(changed.items()):
        record_property(name, value)

    # The pool is far smaller than the sessions: allocations are held, which is
    # the stop rule whose step-past this test is about. Without it the pass
    # would end at the first held request.
    assert changed.get("spill.held_allocations", 0) > 0, changed
    # Stepping past still loses nothing...
    assert changed.get("spill.unspilled_evicted_blocks", 0) == 0, changed
    # ...and starves nobody: turns finished, and every resume reached its
    # session's last prompt end.
    assert turns, "no turn finished in the window"
    assert not short, (
        f"{len(short)} of {len(turns)} turns resumed short (session, floor, "
        "resumed): "
        f"{[(t.session, t.floor, t.result.num_cached_tokens) for t in short[:8]]}"
    )
