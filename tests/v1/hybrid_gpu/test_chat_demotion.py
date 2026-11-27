# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G2.3 (plan v13): a chat's blocks are demoted GPU->RAM at the end of its
turn, not when the GPU comes under pressure.

A chat is priority scheduling's urgent class (`priority <= 0`, the one
`--reserved-priority-slots` keeps slots for), and only that policy gives a
request a class at all. RAM holds its blocks for `chat_resident_s` after each
turn, so the conversation's next turn resumes from RAM; waiting for the GPU's
eviction walk to copy them would leave the tier extending nothing while the
GPU held what RAM is supposed to keep.

Both arms run the same turn on pools with room to spare, so nothing leaves
the GPU for pressure: what is in RAM is there because the request was a chat
and its turn ended. The agent arm shows the pages staying on the GPU.
"""

import pytest

from .engine import EngineSpec
from .workloads import Session, run

_SESSION_BLOCKS = 40
_AGENT_PRIORITY = 10


def _spec(tp: int, chat: bool) -> EngineSpec:
    return EngineSpec(
        family="gdn_fat",
        connector="tiered",
        ram_eviction="gdsf",
        # Room to spare in both tiers: no eviction pressure at all.
        gpu_blocks=256,
        ram_blocks=256,
        ram_ladder_blocks=0,
        # Priority scheduling, with a slot kept for the urgent class.
        chat_slots=1 if chat else 0,
        tp=tp,
    )


def _pages(engines, spec: EngineSpec, priority: int):
    """One finished turn's worth of tokens, and where its pages are."""
    engine = engines.get(spec)
    probe, llm = engine.probe, engine.llm
    session = Session.start(
        seed=53,
        vocab_size=spec.model.vocab_size,
        block_size=probe.block_size,
        num_blocks=_SESSION_BLOCKS,
        unit=probe.hash_block_size,
    )
    run(llm, [session.prompt], priorities=[priority])
    probe.wait_for_copies()
    residency = probe.residency(session.prompt)
    # One mark per block, at its end: a unit inside a block carries no key of
    # its own.
    return residency.blocks(probe.full_attention_group_ids[0])


@pytest.mark.parametrize("tp", [1, 2], ids=lambda tp: f"tp{tp}")
def test_a_chat_is_demoted_when_its_turn_ends(engines, tp, record_property):
    chat = _pages(engines, _spec(tp, chat=True), priority=0)
    record_property("chat.pages", chat)
    # Every page of the turn is in RAM (its own copy, or the GPU's too), with
    # both pools far from full.
    assert chat, "the probe found no blocks"
    assert "G" not in chat, chat

    agent = _pages(engines, _spec(tp, chat=False), priority=_AGENT_PRIORITY)
    record_property("agent.pages", agent)
    # Without the priority policy nothing is a chat, and nothing is under
    # pressure: the pages are the GPU's.
    assert set(agent) == {"G"}, agent
