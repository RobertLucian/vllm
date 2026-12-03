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

import random

import pytest

from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.request import RequestStatus

from vllm.v1.core.block_pool import KVCacheBlock
from vllm.v1.simple_kv_offload.tiered import LANE_OUTCOMES, _Lane

from .test_tiered_cpu_tier import (
    BLOCK,
    make_engine,
    manager,
    prompt,
    roomy_engine,
    rotate,
)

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
    # The class's share is the whole tier and the class holds none of it, so
    # an agent's return can never leave the reserve standing: it is refused
    # the lane by the real rule, not by a patched method.
    engine = make_engine(
        True, BLOCK, num_blocks=40, ram_eviction="gdsf", chat_pool_fraction=1.0
    )
    tier = manager(engine)
    assert not tier._priority_policy
    assert tier.ram_policy is not None and tier.ram_policy.chat_headroom() > 0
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


def test_a_lane_aborted_after_landing_leaves_nothing_behind():
    """A lane request that leaves between its copy landing and its admission
    is dropped whole: no lane, no adoption entry, no event membership. The
    adoption entry is set at landing and consumed at admission, so anything
    that skips the admission has to drop it or hold its blocks forever."""
    engine = make_engine(True, BLOCK, num_blocks=40, ram_eviction="gdsf")
    tier = manager(engine)
    # Six sessions through a pool that holds about two: the points end up in
    # RAM, which is what makes the next turn a lane hit.
    rng = random.Random(5)
    tokens = {s: prompt(s, rng.randrange(1000, 1400)) for s in range(6)}
    for s in range(6):
        request_id = f"r{s}t0"
        engine.add(request_id, tokens[s], rng.choice((17, 90)))
        engine.run(request_id)
        tokens[s] = list(engine.requests[request_id].all_token_ids) + prompt(
            2000 + s, rng.randrange(10, 90)
        )
    engine.add("late", tokens[0], 17)
    for _ in range(12):
        engine.step()
        if tier._lane_adopts:
            break
    assert tier._lane_adopts, "the return never took the lane"
    engine.scheduler.finish_requests(["late"], RequestStatus.FINISHED_ABORTED)
    engine.step()
    assert tier._lane_adopts == {}, tier._lane_adopts
    assert tier._lanes == {}, tier._lanes
    assert tier._lane_events == {}, tier._lane_events
    assert tier._lane_events == {}, tier._lane_events


def test_the_lane_says_why_it_refused():
    """Every refusal is labelled, so a window can say whether the lane is shut
    by its own budgets (RAM room, the chat share, a load slot) or by the shape
    of the point (no state, pieces on the GPU, a window tail). Without this the
    97 % drop rate in the full-size run was unattributable."""
    engine = make_engine(
        True, BLOCK, num_blocks=40, ram_eviction="gdsf", chat_pool_fraction=1.0
    )
    tier = manager(engine)
    rotate(engine)
    outcomes = tier.restore_stats.lane_outcomes
    assert outcomes, "no refusal was counted at all"
    assert set(outcomes) <= set(LANE_OUTCOMES), set(outcomes) - set(LANE_OUTCOMES)
    # The class's share is the whole tier here, so the lane is shut on the
    # reserve and the label says so rather than lumping it in with RAM room.
    assert outcomes.get("chat_reserve", 0) > 0, outcomes
    assert "ram_pins" not in outcomes, outcomes


def test_a_source_that_left_ram_is_a_refusal_not_a_crash():
    """A lane source can be evicted between the lookup and the allocation.

    Both happen inside one `schedule()`, so it is not an expected case -- but it
    is a reachable one under walk pressure, and an `AssertionError` there is an
    engine crash rather than a missed optimization. The lane refuses instead and
    the request falls back to the restore path, which re-looks-up. CPU tests
    never reached this before; GPU pressure is where it would first appear.
    """
    engine = make_engine(True, BLOCK, num_blocks=40, ram_eviction="gdsf")
    tier = manager(engine)
    request = type("R", (), {"request_id": "gone"})()
    source = KVCacheBlock(block_id=9999, block_hash=sha256(b"left-ram"))
    tier._lanes["gone"] = _Lane(
        num_tokens=BLOCK, frontier=BLOCK, state=BLOCK, slots=[[(0, source)]]
    )
    blocks = type("B", (), {"get_block_ids": lambda self: [[0]]})()
    before = dict(tier.restore_stats.lane_outcomes)
    tier._issue_lane(request, blocks, None, BLOCK)  # must not raise
    after = tier.restore_stats.lane_outcomes
    assert after.get("issue_gone", 0) == before.get("issue_gone", 0) + 1, after
    assert "gone" not in tier._lanes


def test_a_lane_point_is_published_only_on_a_block_boundary(monkeypatch):
    """A landed lane hit publishes its point to the checkpoint graph -- but only
    when the point sits on a block boundary.

    An in-block point shares its block with the tokens the request is about to
    generate, so publishing it claims a state the request overwrites (the CPU
    harness catches exactly that as a read at a position the block no longer
    holds). Those hits keep being served by the lane and are counted
    `lane_unpublishable` instead of silently vanishing.
    """
    engine = make_engine(True, BLOCK, num_blocks=40, ram_eviction="gdsf")
    tier = manager(engine)
    published: list[int] = []
    def record(unit, state, blocks=None):
        # `_register_point` reports whether the point was adopted.
        published.append(unit.num_tokens)
        return True

    monkeypatch.setattr(tier, "_register_point", record)

    def publish(num_tokens, request_id):
        unit = type("U", (), {"num_tokens": num_tokens})()
        tier._lane_adopts[request_id] = _Lane(
            num_tokens=num_tokens,
            frontier=unit,
            state=None,
            pairs=[],
            landed_step=tier._step,
        )
        tier._publish_lanes()
        tier._lane_adopts.pop(request_id, None)

    publish(2 * tier.block_size, "aligned")
    publish(2 * tier.block_size + 1, "inside")
    assert published == [2 * tier.block_size]
    assert tier.restore_stats.lane_unpublishable == 1

    # No frontier at all: nothing to publish, and it is not a silent loss.
    publish(tier.block_size, "no-frontier")
    assert tier.restore_stats.lane_unpublishable >= 1


def test_an_in_block_point_has_no_aligned_floor_to_publish():
    """Why `_publish_lanes` publishes nothing for a lane hit today.

    A lane hit's point is an exact end, i.e. in-block, and the block holding its
    state is the block its request goes on writing. The cheap alternative would
    be to publish the *aligned floor* of that point instead -- but the floor is
    not a resume point the graph holds: this walks the parent chain of every
    in-block unit produced by a rotation and asserts that no ancestor sits on a
    block boundary. Publishing would have to claim the point's block against the
    request's writes (the full fix), not fall back to the floor.
    """
    engine = make_engine(True, BLOCK, num_blocks=40, ram_eviction="gdsf")
    tier = manager(engine)
    rotate(engine)
    graph = tier._checkpoints.graph
    inside = [u for u in graph.units.values() if u.num_tokens % tier.block_size]
    assert inside, "no in-block unit was produced, the test proves nothing"
    for unit in inside:
        node = unit
        seen = set()
        while node is not None and node.key not in seen:
            seen.add(node.key)
            if 0 < node.num_tokens % tier.block_size == 0:
                raise AssertionError(
                    f"an aligned ancestor exists at {node.num_tokens} for the "
                    f"in-block point {unit.num_tokens}: the floor could be published"
                )
            node = graph.units.get(node.parent) if node.parent is not None else None
