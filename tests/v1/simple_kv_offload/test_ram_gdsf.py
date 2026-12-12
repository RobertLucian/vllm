# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RamGreedyDualSizeFrequency on a RAM block pool with hand-built sessions: a
page group and three state groups, 1600-token blocks, a fake GPU tier and a
fake clock. Each test checks one property against the pool's own LRU order,
which the `lru` arm keeps."""

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.hybrid_checkpoint.cost import PrefillCostModel, PrefillCosts
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    make_block_hash_with_group_id,
)
from vllm.v1.simple_kv_offload.ram_policy import RamGreedyDualSizeFrequency

pytestmark = pytest.mark.cpu_test

BLOCK = 1600
PAGE = 0
STATES = (1, 2, 3)
HALF_LIFE = 600.0


def unit_key(chain: str, position: int) -> BlockHash:
    return BlockHash(f"{chain}@{position}".encode())


class Session:
    """A chain of pages up to `end`, states at `states_at` (multiples of the
    block), the first `shared` tokens under `prefix`'s keys."""

    def __init__(
        self,
        name: str,
        end: int,
        states_at: tuple[int, ...],
        *,
        prefix: str | None = None,
        shared: int = 0,
    ) -> None:
        self.name = name
        self.key = BlockHash(f"{name}:end".encode())
        self.end = end
        self.units = [
            (p, unit_key(prefix if prefix and p <= shared else name, p))
            for p in range(BLOCK, end + 1, BLOCK)
        ]
        self.states_at = states_at
        self.shared = shared

    def blocks(
        self, *, own_only: bool = True
    ) -> list[tuple[BlockHashWithGroupId, int]]:
        keys = []
        for position, unit in self.units:
            if own_only and position <= self.shared:
                continue
            groups = (PAGE, *STATES) if position in self.states_at else (PAGE,)
            keys += [(make_block_hash_with_group_id(unit, g), position) for g in groups]
        return keys


class Ram:
    def __init__(
        self, num_blocks: int, policy: str = "gdsf", **chat: float | tuple
    ) -> None:
        # One more for the null block.
        self.pool = BlockPool(
            num_blocks + 1, enable_caching=True, hash_block_size=BLOCK
        )
        self.gpu: set[BlockHashWithGroupId] = set()
        self.time = 0.0
        self.policy = RamGreedyDualSizeFrequency(
            self.pool,
            cost=PrefillCosts(total=PrefillCostModel.from_pair(1e-3, 1e-3)),
            page_group_ids=[PAGE],
            state_group_ids=list(STATES),
            block_size=BLOCK,
            half_life_s=HALF_LIFE,
            on_gpu=self.gpu.__contains__,
            # Production passes this (`tiered.py:1025`); without it
            # `_take_duplicates` returns early and duplicates are unreachable.
            gpu_keeps=lambda: self.gpu.__contains__,
            now=lambda: self.time,
            **chat,
        )
        if policy == "gdsf":
            self.pool.eviction_policy = self.policy
        self.gdsf = policy == "gdsf"

    def store(self, keys: list[tuple[BlockHashWithGroupId, int]]) -> None:
        """Copy blocks in under `keys`, evicting what the policy picks."""
        blocks = self.pool.get_new_blocks(len(keys))
        for block, (key, num_tokens) in zip(blocks, keys):
            self.pool._insert_block_hash(key, block, num_tokens=num_tokens)
        self.pool.free_blocks(blocks)
        self.policy.stored([k for k, _ in keys], [b.block_id for b in blocks])

    def add(
        self, session: Session, parent: Session | None = None, chat: bool = False
    ) -> None:
        """`session` finished: RAM holds its own blocks."""
        self.store(session.blocks())
        self.policy.add_session(
            session.key,
            session.end,
            session.units,
            None if parent is None else parent.key,
            chat=chat,
        )

    def evict(self, num_blocks: int) -> None:
        """Make room for `num_blocks` blocks of something else, once the GPU
        dropped the blocks RAM copied (copies are not evicted before)."""
        self.policy._fresh.clear()
        self.policy._fresher.clear()
        filler = Session(f"filler{self.time}-{num_blocks}", num_blocks * BLOCK, ())
        self.store(filler.blocks())
        self.time += 1.0

    def held(self, session: Session) -> list[int]:
        """Positions of `session`'s own pages RAM still holds."""
        cached = self.pool.cached_block_hash_to_block
        return [
            p
            for p, unit in session.units
            if p > session.shared
            and cached.get_one_block(make_block_hash_with_group_id(unit, PAGE))
        ]

    def whole(self, session: Session) -> bool:
        return len(self.held(session)) == len(
            [p for p, _ in session.units if p > session.shared]
        )


def two_sessions(ram: Ram) -> tuple[Session, Session]:
    """A then B, equal sizes (ten pages, states at the 8th and 10th)."""
    a = Session("a", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    b = Session("b", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    ram.add(a)
    ram.add(b)
    return a, b


@pytest.mark.parametrize("policy", ["gdsf", "lru"])
def test_a_session_resumed_often_outlives_one_resumed_once(policy: str):
    """A is older but resumed three times, B once: when RAM must drop one,
    GDSF drops B. LRU drops A, the older."""
    ram = Ram(32, policy)
    a, b = two_sessions(ram)
    for _ in range(3):
        ram.policy.resumed(a.key)
    ram.policy.resumed(b.key)
    ram.evict(16)
    kept, lost = (a, b) if ram.gdsf else (b, a)
    assert ram.whole(kept) and not ram.held(lost)


def test_at_equal_frequency_the_cheaper_tokens_go_first():
    """Equal sizes and frequency: A's ten blocks are the first 16k tokens of
    a context, B's ten the 16k after an 80k prefix on the GPU. Deep tokens
    cost more to recompute (attention grows with context): A goes."""
    ram = Ram(32)
    prefix = Session("prefix", 50 * BLOCK, (50 * BLOCK,))
    for key, _ in prefix.blocks():
        ram.gpu.add(key)
    owner = Session("c", 50 * BLOCK, (50 * BLOCK,), prefix="prefix", shared=50 * BLOCK)
    ram.policy.add_session(owner.key, owner.end, owner.units, None)
    a = Session("a", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    b = Session(
        "b", 60 * BLOCK, (58 * BLOCK, 60 * BLOCK), prefix="prefix", shared=50 * BLOCK
    )
    ram.add(b)
    ram.add(a)
    ram.evict(16)
    assert ram.whole(b) and not ram.held(a)


def test_frequency_decays():
    """A was resumed four times three half-lives ago (a count of 0.5 now), B
    once just now: A goes. Each resumes only at its end, so each is one
    segment."""
    ram = Ram(32)
    a = Session("a", 10 * BLOCK, (10 * BLOCK,))
    b = Session("b", 10 * BLOCK, (10 * BLOCK,))
    ram.add(a)
    ram.add(b)
    for _ in range(4):
        ram.policy.resumed(a.key)
    ram.time += 3 * HALF_LIFE
    ram.policy.resumed(b.key)
    assert ram.policy._freq(ram.policy.sessions[a.key], ram.time) == pytest.approx(0.5)
    # The 6 free blocks, then A's 13.
    ram.evict(19)
    assert ram.whole(b) and not ram.held(a)


def test_sessions_give_up_their_tails_before_a_prefix():
    """A and B resume at their ends and 8 blocks in. Losing the last two
    blocks costs a session those two blocks' prefill; losing the state 8
    blocks in costs it all 8 (no point resumes below). Making room for one
    session's tail takes both tails, not one session's prefix."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.evict(10)
    for s in (a, b):
        assert ram.held(s) == [p for p in range(BLOCK, 8 * BLOCK + 1, BLOCK)]


def test_the_next_turn_inherits_the_count_and_retires_the_last():
    """A's next turn (A2, which extends A's chain) starts with A's count, 4,
    and takes over A's blocks as A retires. An idle session of equal size
    then goes before A2."""
    ram = Ram(35)
    a = Session("a", 8 * BLOCK, (6 * BLOCK, 8 * BLOCK))
    ram.add(a)
    for _ in range(4):
        ram.policy.resumed(a.key)
    a2 = Session(
        "a2", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK), prefix="a", shared=8 * BLOCK
    )
    ram.add(a2, parent=a)
    assert a.key not in ram.policy.sessions
    assert ram.policy.sessions[a2.key].freq == pytest.approx(4.0)
    idle = Session("idle", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    ram.add(idle)
    # A's pages are A2's prefix now; A2 owns them.
    assert ram.policy.owners[unit_key("a", BLOCK)] == {a2.key}
    ram.evict(16)
    assert not ram.held(idle)
    assert ram.whole(a) and ram.whole(a2)


def test_victims_are_a_sessions_tail():
    """A session loses its deepest blocks first and never a middle page."""
    ram = Ram(16)
    s = Session("s", 10 * BLOCK, (4 * BLOCK, 10 * BLOCK))
    ram.add(s)
    ram.evict(5)
    held = ram.held(s)
    assert held == [p for p, _ in s.units][: len(held)]
    assert max(held) < 10 * BLOCK


def test_ram_blocks_under_a_gpu_only_page_are_not_a_tail():
    """The GPU alone holds S's sixth page; RAM holds the pages around it and
    the end's state. Only the blocks past the sixth page may go: losing one
    under it would cut the chain under the GPU's page."""
    ram = Ram(12)
    s = Session("s", 10 * BLOCK, (10 * BLOCK,))
    keys = s.blocks()
    gpu_page = make_block_hash_with_group_id(unit_key("s", 6 * BLOCK), PAGE)
    ram.gpu.add(gpu_page)
    ram.store([(k, n) for k, n in keys if k != gpu_page])
    ram.policy.add_session(s.key, s.end, s.units, None)
    tail = 4 + len(STATES)
    ram.evict(tail)
    assert ram.held(s) == [p for p in range(BLOCK, 6 * BLOCK, BLOCK)]


def test_blocks_past_a_hole_go_before_any_value():
    """S is resumed often, but its fifth page is in neither tier: its pages
    past the hole resume nothing and go before an idle session's tail."""
    ram = Ram(31)
    s = Session("s", 10 * BLOCK, (4 * BLOCK, 10 * BLOCK))
    hole = make_block_hash_with_group_id(unit_key("s", 5 * BLOCK), PAGE)
    ram.store([(k, n) for k, n in s.blocks() if k != hole])
    ram.policy.add_session(s.key, s.end, s.units, None)
    for _ in range(5):
        ram.policy.resumed(s.key)
    idle = Session("idle", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    ram.add(idle)
    ram.evict(5 + len(STATES))
    assert ram.whole(idle)
    assert ram.held(s) == [BLOCK, 2 * BLOCK, 3 * BLOCK, 4 * BLOCK]
    assert ram.policy.stats.dead == 5 + len(STATES)


def test_a_session_with_nothing_of_its_own_retires():
    """B's blocks are all A's (a turn that added nothing): B retires once its
    exclusive tail is gone, and A's blocks become A's alone again."""
    ram = Ram(40)
    a = Session("a", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    ram.add(a)
    b = Session("b", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK), prefix="a", shared=10 * BLOCK)
    ram.policy.add_session(b.key, b.end, b.units, None)
    assert b.key not in ram.policy.sessions
    assert ram.policy.owners[unit_key("a", BLOCK)] == {a.key}
    assert ram.policy.stats.retired == 1


def test_two_keys_at_a_sessions_end_are_one_point():
    """A's end holds every group's blocks under two keys (an exact-end state
    and the hash unit there): one resume point, not a segment of its own.
    A still ranks, below B (resumed three times), and loses its tail first."""
    ram = Ram(40)
    a = Session("a", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    a.units.append((10 * BLOCK, BlockHash(b"a:frontier@end")))
    ram.store(a.blocks())
    ram.policy.add_session(a.key, a.end, a.units, None)
    b = Session("b", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    ram.add(b)
    assert ram.policy._score(ram.policy.sessions[a.key], ram.time) < float("inf")
    for _ in range(3):
        ram.policy.resumed(b.key)
    ram.evict(10)
    assert ram.whole(b)
    held = ram.held(a)
    assert 10 * BLOCK not in held
    assert set(range(BLOCK, 8 * BLOCK + 1, BLOCK)) <= set(held)
    assert ram.policy.stats.unranked == 0


def queue(*sessions: Session) -> list[tuple[BlockHashWithGroupId, ...]]:
    """What `TieredCPUOffloadScheduler.observe_queue` passes for requests
    queued in this order (the head first), each resuming at its session's
    end: its pages from the first, then the states there."""
    requests = []
    for session in sessions:
        end = session.units[-1][1]
        keys = [make_block_hash_with_group_id(u, PAGE) for _, u in session.units]
        keys += [make_block_hash_with_group_id(end, g) for g in STATES]
        requests.append(tuple(keys))
    return requests


def store_but(ram: Ram, session: Session, gpu_only: int) -> None:
    """`session` finished with the GPU alone holding its blocks at
    `gpu_only` (the page and the states there): RAM holds the rest."""
    end = {key for key, n in session.blocks() if n == gpu_only}
    ram.gpu.update(end)
    ram.store([(key, n) for key, n in session.blocks() if key not in end])
    ram.policy.add_session(session.key, session.end, session.units, None)


def has_states(ram: Ram, session: Session, position: int) -> bool:
    """Whether RAM holds every group's state at `position` of `session`."""
    cached = ram.pool.cached_block_hash_to_block
    unit = dict(session.units)[position]
    return all(
        cached.get_one_block(make_block_hash_with_group_id(unit, g)) for g in STATES
    )


@pytest.mark.parametrize("queued", [True, False])
def test_a_queued_requests_session_goes_last(queued: bool):
    """A is older than B and resumed less, so RAM would drop A first. A
    request waiting in the queue resumes from A: RAM drops B instead, as
    that request is the next to read A's blocks."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.policy.resumed(b.key)
    if queued:
        ram.policy.queued(queue(a))
    ram.evict(16)
    kept, lost = (a, b) if queued else (b, a)
    assert ram.whole(kept) and not ram.held(lost)
    assert ram.policy.stats.queued == 0


def test_queued_requests_give_up_the_back_of_the_queue_first():
    """Only queued requests' blocks are left to evict, each request resuming
    at its session's end. The request queued last loses its end first (its
    last page and the states there, whole), then its 9th page, and still
    resumes at its state 8 blocks in; the queue's head keeps all of its
    own."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.policy.queued(queue(a, b))
    # B's end (its last page and the states there), then its 9th page.
    ram.evict(5)
    assert ram.whole(a)
    assert ram.held(b) == [p * BLOCK for p in range(1, 9)]
    assert has_states(ram, b, 8 * BLOCK)
    assert ram.policy.stats.queued == 5


def resuming_at(session: Session, position: int) -> tuple[BlockHashWithGroupId, ...]:
    """A queued request's keys when it resumes at `position` of `session`:
    its pages from the first, then the states there."""
    unit = dict(session.units)[position]
    pages = [make_block_hash_with_group_id(u, PAGE) for p, u in session.units]
    return tuple(pages[: position // BLOCK]) + tuple(
        make_block_hash_with_group_id(unit, g) for g in STATES
    )


def test_what_a_queued_request_can_no_longer_read_goes_first():
    """B's request waits at B's end, behind A's. With only queued blocks
    left, B gives up its end's states: it resumes 8 blocks in now, and its
    keys are found again there, so B's pages past that are blocks nothing
    reads. Once A's request is admitted, those pages go before A's (which A
    resumes from, but no request waits for)."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.policy.queued(queue(a, b))
    ram.evict(3)
    ram.policy.queued([resuming_at(b, 8 * BLOCK)])
    # The 3 blocks the last eviction stored (no session's), then B's 9th
    # page and what is left of its end.
    ram.evict(5)
    assert ram.whole(a)
    assert ram.held(b) == [p * BLOCK for p in range(1, 9)]


def test_a_queued_request_past_a_sessions_reach_keeps_its_pages():
    """R's request is queued at its own end, past session S's: R (a turn
    that ran on from S and was preempted) owns no session yet. S resumes
    only 8 blocks in, so its pages past that are blocks S does not read, but
    R does: they stay, and an idle session's end goes instead."""
    ram = Ram(34)
    s = Session("s", 10 * BLOCK, (8 * BLOCK,))
    r = Session("r", 12 * BLOCK, (12 * BLOCK,), prefix="s", shared=10 * BLOCK)
    ram.add(s)
    ram.store(r.blocks())
    idle = Session("idle", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    ram.add(idle)
    ram.policy.queued(queue(r))
    ram.evict(2)
    assert ram.whole(s) and ram.whole(r)
    assert ram.held(idle) == [p * BLOCK for p in range(1, 10)]


def test_the_back_of_the_queue_goes_first_while_its_copies_are_fresh():
    """B was copied to RAM just now, A two evictions before: B's copies are
    fresh (the GPU may still hold the blocks they copy). With only queued
    blocks left, the back of the queue (B) still gives first: its copies
    being fresh is no reason to take the head's."""
    ram = Ram(33)
    a = Session("a", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    b = Session("b", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    ram.add(a)
    ram.store(Session("orphan", BLOCK, ()).blocks())
    ram.add(b)
    ram.policy.queued(queue(a, b))
    # Room for 5 blocks without `Ram.evict`, which forgets fresh copies: the
    # orphan, then B's end (its last page and the states there).
    ram.store(Session("filler", 5 * BLOCK, ()).blocks())
    assert ram.whole(a)
    assert ram.held(b) == [p * BLOCK for p in range(1, 10)]
    assert not has_states(ram, b, 10 * BLOCK)
    assert ram.policy.stats.queued == 4


def test_a_queued_request_keeps_the_ram_blocks_under_its_gpu_tail():
    """The GPU alone holds B's end (its last page and the states there); RAM
    holds the rest of B, and A. With only queued blocks left, B's RAM blocks
    stay although B is at the back of the queue: they are the chain under
    the GPU's part, which would resume nothing without them. A gives its
    end instead."""
    ram = Ram(28)
    a = Session("a", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    b = Session("b", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    ram.add(a)
    store_but(ram, b, 10 * BLOCK)
    ram.policy.queued(queue(a, b))
    ram.evict(4)
    assert ram.held(b) == [p * BLOCK for p in range(1, 10)]
    assert has_states(ram, b, 8 * BLOCK)
    assert ram.held(a) == [p * BLOCK for p in range(1, 10)]
    assert ram.policy.stats.queued == 4


def test_with_only_blocks_under_the_gpus_left_the_back_is_cut_first():
    """The GPU alone holds both sessions' ends, RAM the rest. With only
    queued blocks left, the back of the queue gives the deepest of its
    blocks under its GPU part (its pages: its requests resume at its end),
    rather than the pool's LRU order taking the head's older blocks."""
    ram = Ram(24)
    a = Session("a", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    b = Session("b", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    store_but(ram, a, 10 * BLOCK)
    store_but(ram, b, 10 * BLOCK)
    ram.policy.queued(queue(a, b))
    ram.evict(4)
    assert ram.held(a) == [p * BLOCK for p in range(1, 10)]
    assert has_states(ram, a, 8 * BLOCK)
    assert ram.held(b) == [p * BLOCK for p in range(1, 6)]
    assert ram.policy.stats.queued == 4
    assert ram.policy.stats.unranked == 0


def test_a_session_ranks_again_once_its_request_leaves_the_queue():
    """A's request waits, so B gives its end although B was resumed more.
    Once A's request is admitted, A ranks again: the next eviction takes
    A's end, the cheaper tail, and not B's prefix."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.policy.resumed(b.key)
    ram.policy.queued(queue(a))
    ram.evict(4)
    assert ram.whole(a)
    assert ram.held(b) == [p * BLOCK for p in range(1, 10)]
    ram.policy.queued([])
    # The 4 blocks the last eviction stored (no session's), B's 9th page
    # (it resumes 8 blocks in now), then A's end.
    ram.evict(9)
    assert ram.held(a) == [p * BLOCK for p in range(1, 10)]
    assert ram.held(b) == [p * BLOCK for p in range(1, 9)]


def test_the_sessions_a_queued_block_holds_a_key_of_are_ranked_again():
    """B's last page also holds a page of C (a block can carry several keys).
    Both are queued; with only queued blocks left, B's end goes, C's 3rd
    page with it. Once their keys are found again (C's request resumes
    nowhere now, B's 8 blocks in), nothing reads what RAM holds of C: it
    goes next, before any more of B's."""
    ram = Ram(24)
    b = Session("b", 10 * BLOCK, (8 * BLOCK, 10 * BLOCK))
    c = Session("c", 6 * BLOCK, (6 * BLOCK,))
    ram.add(b)
    shared = make_block_hash_with_group_id(unit_key("c", 3 * BLOCK), PAGE)
    ram.store([(key, n) for key, n in c.blocks() if key != shared])
    ram.policy.add_session(c.key, c.end, c.units, None)
    last_page = make_block_hash_with_group_id(unit_key("b", 10 * BLOCK), PAGE)
    block = ram.pool.cached_block_hash_to_block.get_one_block(last_page)
    ram.pool._insert_block_hash(shared, block, num_tokens=3 * BLOCK)
    ram.policy.queued(queue(c, b))
    ram.evict(4)
    assert ram.held(b) == [p * BLOCK for p in range(1, 10)]
    ram.policy.queued([(), resuming_at(b, 8 * BLOCK)])
    # The 4 blocks the last eviction stored (no session's), then what
    # nothing reads: C's 8 blocks and B's 9th page (B resumes 8 blocks in).
    ram.evict(13)
    assert not ram.held(c) and not has_states(ram, c, 6 * BLOCK)
    assert ram.held(b) == [p * BLOCK for p in range(1, 9)]


# --- G2.2 (plan v13): floors, never selected --------------------------


def test_a_running_requests_point_is_never_cut():
    """A running request holds its resume point (`hold`: its exact end, its
    loop start, the states it kept). A cut stops above the deepest point one
    claims, so RAM frees the tail past it and never the point: the request
    resumes where it meant to."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    eighth = dict(a.units)[8 * BLOCK]
    ram.policy.hold([eighth])
    ram.evict(16)
    # A's held point and everything under it stay; only its tail past the
    # point goes.
    assert ram.held(a) == [p * BLOCK for p in range(1, 9)]
    assert not has_states(ram, a, 10 * BLOCK)


def test_the_exact_end_a_running_request_holds_keeps_the_whole_tail():
    """A request holds the point it resumes at, and a refusal is not a
    licence to take the rest: with its end held, A gives nothing and B goes
    whole."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.policy.hold([dict(a.units)[10 * BLOCK]])
    ram.evict(16)
    assert ram.whole(a)
    assert not ram.held(b)


def test_a_queued_requests_point_is_never_cut():
    """A queued request lists the keys it resumes from (`queued`): a cut
    stops above the deepest of them, and what it lists is not a victim at
    all."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.policy.queued([resuming_at(a, 8 * BLOCK)])
    ram.evict(16)
    assert ram.held(a) == [p * BLOCK for p in range(1, 9)]
    assert not has_states(ram, a, 10 * BLOCK)


def test_an_idle_session_still_gives_its_tail():
    """Nothing holds an idle session's points: it is cut as before, so the
    floors protect a live request, not a session from being evicted."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.evict(10)
    for session in (a, b):
        assert ram.held(session) == [p * BLOCK for p in range(1, 9)]


def test_a_cut_leaves_a_contiguous_prefix():
    """Every cut is top-down and whole: what a session keeps is the blocks
    from the start up to a point, never a hole in the middle. Losing a hole
    would take the state under it with the blocks that back it, and the
    session would re-read from the start anyway."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    ram.policy.hold([dict(a.units)[8 * BLOCK]])
    for _ in range(4):
        ram.evict(6)
        for session in (a, b):
            positions = [p // BLOCK for p in ram.held(session)]
            assert positions == list(range(1, len(positions) + 1)), positions


def test_a_whole_session_is_just_its_deepest_cut():
    """An idle session is not a special case: cutting its tail makes the
    segment under it the tail, so one eviction takes the tail and then the
    segment below (the crossover), and a session with nothing left to give
    retires. B, resumed three times, keeps its own whole."""
    ram = Ram(32)
    a, b = two_sessions(ram)
    for _ in range(3):
        ram.policy.resumed(b.key)
    ram.evict(16)
    assert not has_states(ram, a, 10 * BLOCK)
    assert not has_states(ram, a, 8 * BLOCK)
    assert ram.whole(b)


# --- G2.3 (plan v13): the chat class -----------------------------------


def test_a_chat_is_resident_for_its_window():
    """A is a chat and would go first on value (older, nobody resumed it).
    Inside its window it is not a candidate at all: B, an agent, goes
    instead. Nothing is reserved for the class: B held the tier's blocks
    right up to the eviction."""
    ram = Ram(32, chat_pool_fraction=1.0)
    a, b = two_sessions(ram)
    ram.policy.sessions[a.key].chat = True
    ram.evict(16)
    assert ram.whole(a) and not ram.held(b)


def test_a_chat_competes_on_value_once_its_window_is_over():
    """Past `chat_resident_s` the class ranks like anyone else: A's frequency
    kept decaying, and B (resumed three times) is worth more, so A goes."""
    ram = Ram(32, chat_resident_s=100.0, chat_pool_fraction=1.0)
    a, b = two_sessions(ram)
    ram.policy.sessions[a.key].chat = True
    for _ in range(3):
        ram.policy.resumed(b.key)
    ram.time += 200.0
    ram.evict(16)
    assert not ram.held(a) and ram.whole(b)


def test_a_chat_flood_is_capped_oldest_first():
    """Three chats, all resident and none idle, are over the class's 15% of
    the tier (8 of 59 blocks): the cap overrides the window, and the oldest
    chat goes first -- the newest chats hold more of themselves than it does,
    and the agent B is not touched at all."""
    ram = Ram(58)
    c1 = Session("c1", 10 * BLOCK, (10 * BLOCK,))
    c2 = Session("c2", 10 * BLOCK, (10 * BLOCK,))
    c3 = Session("c3", 10 * BLOCK, (10 * BLOCK,))
    b = Session("b", 10 * BLOCK, (10 * BLOCK,))
    ram.add(c1, chat=True)
    for _ in range(3):
        ram.policy.resumed(c1.key)  # the most valuable chat, and the oldest
    ram.time += 1.0
    ram.add(c2, chat=True)
    ram.time += 1.0
    ram.add(c3, chat=True)
    ram.add(b)
    assert ram.policy._chat_usage() > ram.policy._chat_cap
    # The 7 free blocks, then C1's 13: the cap overrides its window and its
    # value, and the oldest chat goes before the class's own newer ones.
    ram.evict(20)
    assert not ram.held(c1)
    assert len(ram.held(c2)) > len(ram.held(c1))
    assert ram.whole(b)


def _kinds(stats) -> dict[str, int]:
    return {
        "orphans": stats.orphans,
        "duplicates": stats.duplicates,
        "session_blocks": stats.session_blocks,
        "dead": stats.dead,
        "queued": stats.queued,
        "unranked": stats.unranked,
    }


def test_measure_what_the_duplicate_kind_costs():
    """S1 of the duplicate plan: a measurement, not an assertion.

    The live pod reports 75% of RAM evictions as `duplicate` -- copies of blocks
    the GPU still keeps. This measures the age at which such a copy is taken
    (waste if large, churn if small) and whether a duplicate pass ever also
    charges a live session.
    """
    ram = Ram(num_blocks=8)
    ram.time = 0.0
    print("\nround  age_at_evict  duplicates  session_blocks")
    ages: list[float] = []
    total = [0, 0]
    for round_no in range(5):
        session = Session(f"s{round_no}", 2 * BLOCK, ())
        ram.add(session)
        ram.time += 1.0
        # The turn resumed: the GPU holds these keys again, so the RAM copies
        # are redundant from here on.
        ram.gpu.update(key for key, _ in session.blocks())
        waited = float(round_no + 1)
        ram.time += waited

        before = _kinds(ram.policy.stats)
        # Pressure WITHOUT storing: allocating makes the pool evict and
        # manufactures no unowned "fresh" blocks for `_take_orphans` to prefer
        # (storing a filler, what `evict` does, hides the duplicate path).
        ram.policy._fresh.clear()
        ram.policy._fresher.clear()
        held = ram.pool.get_new_blocks(2)
        after = _kinds(ram.policy.stats)
        dup = after["duplicates"] - before["duplicates"]
        ses = after["session_blocks"] - before["session_blocks"]
        taken = {k: v - before[k] for k, v in after.items() if v != before[k]}
        total[0] += dup
        total[1] += ses
        total[1] += taken.get("orphans", 0)
        if dup:
            ages.append(waited)
        print(f"{round_no:>5}  {waited:>12.1f}  {dup:>10}  {ses:>14}   {taken}")
        ram.pool.free_blocks(held)

    ages.sort()
    median = ages[len(ages) // 2] if ages else 0.0
    print(
        f"total: duplicates={total[0]} session_blocks={total[1]} "
        f"median_age_of_duplicate={median:.1f} steps "
        f"free_now={ram.pool.get_num_free_blocks()}"
    )
    assert total[0] + total[1] > 0, "no victim was taken at all"


def test_a_redundant_copy_is_marked_and_taken_in_the_same_pass():
    """The mark and the take happen in one pass, so the age recorded is 0.

    That is the honest limit of marking on the policy side: `_take_duplicates`
    is the only place the policy sees `gpu_keeps`, and it takes everything it
    marks until the request is filled. A real age needs the mark at the moment
    the key returns to the GPU -- the landing path in `tiered.py`, not here.
    """
    ram = Ram(num_blocks=4)
    ram.time = 0.0
    session = Session("a", 4 * BLOCK, ())
    ram.add(session)
    ram.gpu.update(key for key, _ in session.blocks())  # a restore landed

    before_count = ram.policy.stats.reclaim_age_count
    assert not ram.policy._reclaimable, "nothing marked before any pressure"

    ram.time = 1.0
    ram.policy._fresh.clear()
    ram.policy._fresher.clear()
    held = ram.pool.get_new_blocks(1)

    # Taken under pressure, counted once, and the age is the same pass: 0.
    assert ram.policy.stats.reclaim_age_count == before_count + 1
    assert ram.policy.stats.reclaim_age_sum_s == 0.0
    assert ram.policy.stats.duplicates >= 1
    assert not ram.policy._reclaimable
    ram.pool.free_blocks(held)


def test_a_copy_marked_at_landing_records_a_real_age_when_reclaimed():
    """`mark_reclaimable` is what the landing path calls: the GPU holds the key
    again, so the RAM copy is redundant but kept. The age between that mark and
    the reclaim is the number that says whether the tier is spending capacity on
    redundancy (large age) or just churning (small)."""
    ram = Ram(num_blocks=4)
    ram.time = 0.0
    session = Session("a", 4 * BLOCK, ())
    ram.add(session)
    blocks = [
        b for b in ram.pool.free_block_queue.iter_blocks_after(None) if b.block_id
    ]
    ram.gpu.update(key for key, _ in session.blocks())

    ram.time = 10.0
    ram.policy.mark_reclaimable(blocks)  # what `_lane_landed` does
    assert ram.policy._reclaimable, "the copies are marked, not freed"

    ram.time = 40.0
    before_count = ram.policy.stats.reclaim_age_count
    before_sum = ram.policy.stats.reclaim_age_sum_s
    ram.policy._fresh.clear()
    ram.policy._fresher.clear()
    held = ram.pool.get_new_blocks(1)

    assert ram.policy.stats.reclaim_age_count == before_count + 1
    # The age is 30 s, not 0: the mark happened at landing, not at eviction.
    assert ram.policy.stats.reclaim_age_sum_s >= before_sum + 30.0
    ram.pool.free_blocks(held)
