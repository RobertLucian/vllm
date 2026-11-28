# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G4.2 (plan v13): the return lane's ordering and its share of the tier.

Two rules, both about who gets the lane when not everyone can:

- **The load budget.** A lane hit costs a load event, and the scheduler bounds
  those (`max_num_inflight_kv_loads`). Reporting a hit with no slot free only
  pins RAM blocks for a hit the scheduler will not take, and re-looks-up next
  pass: so the lookup refuses one instead.
- **The chat reserve.** The chat class's share of the RAM tier
  (`chat_pool_fraction`, G2.3) is a reserve the rest of the traffic has to
  leave standing. A lane hit pins its sources *before* the scheduler admits
  the request, so an agent's return has to leave that much free; a chat's does
  not.

Ordering within the lane -- a returning chat ahead of every agent return, then
by arrival -- is the scheduler's own `_pick_head` over its async-KV queue
(`(priority, arrival)`), which the lane goes through by being an async hit at
all; the tests here pin the two bounds the lane itself owns.
"""

import pytest

from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash

from .test_tiered_cpu_tier import BLOCK, make_engine, manager, roomy_engine, rotate

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def test_no_more_lane_loads_in_flight_than_the_limit():
    """With one load slot, a lane hit is reported only when the slot is free:
    every accepted hit is taken with nothing else in flight."""
    engine = make_engine(
        True, BLOCK, num_blocks=40, max_num_inflight_kv_loads=1
    )
    tier = manager(engine)
    original = tier._lane_hit
    taken: list[int] = []

    def recording(request, plan, local_hit):
        out = original(request, plan, local_hit)
        if out is not None:
            taken.append(len(tier._reqs_to_load))
        return out

    tier._lane_hit = recording  # type: ignore[method-assign]
    rotate(engine)
    assert taken, "no lane hit was taken at all"
    # The budget is one: a hit may only be reported with no load in flight.
    assert max(taken) == 0, taken


def test_an_agent_return_leaves_the_chat_reserve_standing():
    """An agent's return is refused the lane while the chat class's share is
    not free in RAM -- and the sessions still resume where they should, on
    the restore path, which waits for room instead of pinning it."""
    engine = make_engine(True, BLOCK, num_blocks=40)
    tier = manager(engine)
    assert not tier._priority_policy
    # Every request is an agent here (the chat class only exists under
    # `policy="priority"`), and its share is never free.
    tier._chat_headroom = lambda: 10**9  # type: ignore[method-assign]
    resumed = rotate(engine)
    assert tier.restore_stats.lane_hits == 0, tier.restore_stats
    expected = rotate(roomy_engine(True, BLOCK))
    assert resumed[1:] == expected[1:]


def test_chat_headroom_is_the_class_share_of_the_tier():
    """The reserve a lane hit has to leave is exactly what the class may still
    take under `chat_pool_fraction`, never negative."""
    engine = make_engine(True, BLOCK, num_blocks=400, ram_eviction="gdsf")
    policy = manager(engine).ram_policy
    assert policy is not None
    assert policy._chat_blocks == 0
    assert policy.chat_headroom() == policy._chat_cap
    policy._chat_blocks = policy._chat_cap + 5
    assert policy.chat_headroom() == 0
    policy._chat_blocks = 2
    assert policy.chat_headroom() == policy._chat_cap - 2
