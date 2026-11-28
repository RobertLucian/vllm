# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded step-past of the waiting loop's own stop rules (plan v13, G0.5).

A waiting request the loop cannot schedule for one of its own stop rules --
`deferred_step`, `aligned_chunk_zero`, or an allocation the spill guard holds --
is stepped over instead of ending the pass there, so the requests behind it are
looked at this pass. The head keeps its place, because skipped requests are
prepended to their queue in order (`step_skipped_waiting`), and is retried next
pass with a fresh budget.

`_STEP_PAST_BUDGET` bounds one pass. A held allocation is the one stop rule
where stepping past can starve the head -- what it waits for is room another
request could take -- so after `_STEP_PAST_STARVE_PASSES` passes in which the
waiting head was refused and stayed the head, a pass steps over nobody.
"""

import pytest

from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import (
    _STEP_PAST_BUDGET,
    _STEP_PAST_STARVE_PASSES,
)
from vllm.v1.core.sched.scheduler import Scheduler

from .hybrid_checkpoint.test_tiered_cpu_tier import BLOCK
from .hybrid_checkpoint.test_speculative_frontiers import DRAFTS, speculative_config
from .hybrid_checkpoint.utils import (
    add_request,
    make_hybrid_scheduler,
    prompt,
    tiered_cpu_connector,
)

pytestmark = pytest.mark.cpu_test

REASON = "held_allocation"


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def make_scheduler(num_cpu_blocks: int = 64) -> Scheduler:
    """A hybrid scheduler with the tiered connector, so the held-allocation
    path (`KVCacheManager.spill_hold`, `SpillGuard.note_held`) is in play."""
    return make_hybrid_scheduler(
        block_size=BLOCK,
        num_blocks=90,
        max_num_batched_tokens=256,
        ring=0,
        hash_block_size=BLOCK,
        prefix_match_unit=None,
        speculative_config=speculative_config(),
        num_speculative_blocks=DRAFTS,
        mamba_frontier_checkpoint=True,
        kv_transfer_config=tiered_cpu_connector(num_cpu_blocks),
    )


def add_waiting(scheduler: Scheduler, count: int) -> list[str]:
    """`count` waiting requests, one after another; returns their ids in queue
    order."""
    ids = []
    for i in range(count):
        request_id = f"w{i}"
        add_request(scheduler, request_id, prompt(i, 4 * BLOCK), 4)
        ids.append(request_id)
    return ids


def hold_every_allocation(scheduler: Scheduler) -> None:
    """Leave the manager as the guard leaves it while it holds an allocation:
    `allocate_slots` gives nothing back and `spill_hold` is set. The connector
    does not object to passing the request (`admission="legacy"`), so the
    step-past is what lets the loop go on."""
    manager = scheduler.kv_cache_manager
    manager.allocate_slots = lambda *args, **kwargs: None  # type: ignore[method-assign]
    manager.spill_hold = 8


def waiting_ids(scheduler: Scheduler) -> list[str]:
    return [request.request_id for request in scheduler.waiting]


def test_a_pass_goes_on_past_a_held_allocation() -> None:
    scheduler = make_scheduler()
    ids = add_waiting(scheduler, 4)
    hold_every_allocation(scheduler)

    output = scheduler.schedule()

    # Nothing was admitted...
    assert not output.num_scheduled_tokens
    # ...the loop went past every request whose allocation the guard held...
    assert scheduler.step_pasts[REASON] == 4
    # ...and every request is still waiting, in its own order (the head keeps
    # its place: skipped requests are prepended in order).
    assert waiting_ids(scheduler) == ids
    # Nothing was left behind: the budget was not reached.
    assert scheduler.step_past_left_behind[REASON] == 0


def test_the_budget_bounds_one_pass() -> None:
    scheduler = make_scheduler()
    add_waiting(scheduler, _STEP_PAST_BUDGET + 4)
    hold_every_allocation(scheduler)

    scheduler.schedule()

    assert scheduler.step_pasts[REASON] == _STEP_PAST_BUDGET
    # The refusal past the budget leaves the requests still queued behind that
    # head unlooked: 4 of the 20 are left, the refused head and 3 behind it.
    assert scheduler.step_past_left_behind[REASON] == 3


def test_the_head_gets_the_pass_to_itself_after_the_starvation_bound() -> None:
    scheduler = make_scheduler()
    ids = add_waiting(scheduler, 4)
    hold_every_allocation(scheduler)

    for _ in range(_STEP_PAST_STARVE_PASSES):
        scheduler.schedule()
    stepped = scheduler.step_pasts[REASON]
    assert stepped == 4 * _STEP_PAST_STARVE_PASSES
    assert scheduler.step_past_left_behind[REASON] == 0
    assert scheduler._head_starve_passes == _STEP_PAST_STARVE_PASSES

    # The head has been refused this many passes in a row: the next pass steps
    # over nobody, so the head has it to itself.
    scheduler.schedule()
    assert scheduler.step_pasts[REASON] == stepped
    assert scheduler.step_past_left_behind[REASON] == 3
    assert waiting_ids(scheduler) == ids


def test_scheduling_the_head_clears_the_bound() -> None:
    """The head going leaves the streak at zero, so the next head gets the full
    budget rather than inheriting the starvation bound."""
    scheduler = make_scheduler()
    add_waiting(scheduler, 3)
    hold_every_allocation(scheduler)

    scheduler.schedule()
    assert scheduler._head_starve_passes == 1

    # The guard lets go (`allocate_slots` is an instance attribute here, so
    # deleting it restores the class method): the head is admitted and leaves
    # the waiting queue.
    del scheduler.kv_cache_manager.allocate_slots  # type: ignore[attr-defined]
    scheduler.kv_cache_manager.spill_hold = 0
    scheduler.schedule()
    assert scheduler._head_starve_passes == 0
    assert scheduler.step_pasts[REASON] == 3


SPEC_PADDING = "spec_padding"


def test_a_pass_goes_on_past_spec_padding(monkeypatch) -> None:
    """The scheduler's own stop rule (G4.3): a request whose padded step does
    not fit what is left of the pass is refused and stepped over, like the
    geometry rules, so the requests behind it are looked at this pass instead
    of waiting for the next one."""
    scheduler = make_scheduler()
    # A first request caches a prompt; the second asks for that prompt plus
    # one token, so its lookup leaves it one token short of done: one token
    # to compute, padded to `1 + num_spec_tokens`.
    shared = prompt(0, 4 * BLOCK)
    add_request(scheduler, "warm", shared, 4)
    scheduler.schedule()
    add_request(scheduler, "d0", shared + [1], 4)
    # Its padded step now needs more tokens than a pass has (the budget is
    # `make_hybrid_scheduler`'s 256) and fits the model's length, so it is
    # refused for `spec_padding` and nothing else.
    monkeypatch.setattr(scheduler, "num_spec_tokens", 300)
    behind = [f"b{i}" for i in range(3)]
    for i, request_id in enumerate(behind):
        add_request(scheduler, request_id, prompt(100 + i, 4 * BLOCK), 4)

    output = scheduler.schedule()

    # Refused once, and nothing was left behind: the pass went on.
    assert scheduler.step_pasts[SPEC_PADDING] == 1
    assert scheduler.step_past_left_behind[SPEC_PADDING] == 0
    # The pass went on: the request right behind it was admitted in it
    # (the others wait for the next pass's token budget, not for this rule).
    assert "b0" in output.num_scheduled_tokens
    # And the refused request keeps its place, to be retried next pass.
    assert "d0" in {request.request_id for request in scheduler.waiting}
