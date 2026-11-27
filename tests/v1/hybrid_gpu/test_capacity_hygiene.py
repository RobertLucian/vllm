# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G2.4 (plan v13): the RAM tier's capacity is its distinct keys.

Two chats that share a prefix must hold one RAM copy of it, not two: a second
copy of a key RAM already holds is a margin, not capacity, and at equal pools
that margin is most of the advantage the extending tier is supposed to have.
`_uncopied` skips a key RAM holds on the lazy path; the eager path (what keeps
the chat class resident) now does too, and `duplicate_ram_blocks` counts any
that get through.

The gauge the window reads is `vllm:tiered_kv_distinct_blocks` per tier: one
prefill counted once, however many blocks carry it.
"""

import pytest

from .engine import EngineSpec
from .workloads import Session, run

_SESSION_BLOCKS = 40


def _spec(tp: int) -> EngineSpec:
    return EngineSpec(
        family="gdn_fat",
        connector="tiered",
        ram_eviction="gdsf",
        gpu_blocks=256,
        ram_blocks=256,
        ram_ladder_blocks=0,
        chat_slots=1,
        tp=tp,
    )


def _session(probe, spec: EngineSpec, seed: int, shared: list[int] | None = None):
    return Session.start(
        seed=seed,
        vocab_size=spec.model.vocab_size,
        block_size=probe.block_size,
        num_blocks=_SESSION_BLOCKS,
        unit=probe.hash_block_size,
        shared_prefix=shared,
    )


@pytest.mark.parametrize("tp", [1, 2], ids=lambda tp: f"tp{tp}")
def test_a_shared_prefix_has_one_ram_copy(engines, tp, record_property):
    engine = engines.get(_spec(tp))
    probe, llm = engine.probe, engine.llm
    fa = probe.full_attention_group_ids[0]
    first = _session(probe, _spec(tp), 61)
    run(llm, [first.prompt], priorities=[0])
    probe.wait_for_copies()
    second = _session(probe, _spec(tp), 62, shared=first.prompt)
    run(llm, [second.prompt], priorities=[0])
    probe.wait_for_copies()

    shared = probe.block_ids(first.prompt, fa, "ram")
    reused = probe.block_ids(second.prompt, fa, "ram")[: len(shared)]
    record_property("shared_blocks", str(len(shared)))
    assert shared and all(block is not None for block in shared), shared
    # The prefix's page blocks are the same RAM blocks for both prompts: one
    # copy, and the second session's store skipped what RAM already held.
    assert reused == shared, (shared, reused)

    distinct, duplicates = probe.distinct_blocks()
    record_property("distinct", str(distinct))
    record_property("duplicate_ram_blocks", duplicates)
    assert distinct["ram"] > 0 and distinct["gpu"] > 0, distinct
    assert duplicates == 0, duplicates
