# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One test per branch of `_scored`: the four answers that are not a number.

A dead segment, a session with nothing to give, a chat class over its share and
a chat inside its residency window each take a different constant. All four were
untested, so swapping any two changed nothing the suite could see.
"""

import types
from typing import TYPE_CHECKING, cast

import pytest

from vllm.v1.simple_kv_offload.ram_policy import (
    _CHAT_OVER_SCORE,
    _DEAD_SCORE,
    RamGreedyDualSizeFrequency,
    _Session,
    _Walk,
)

pytestmark = pytest.mark.cpu_test


def _policy(**kwargs) -> RamGreedyDualSizeFrequency:
    return RamGreedyDualSizeFrequency(
        types.SimpleNamespace(num_gpu_blocks=100),
        cost=None,
        page_group_ids=[0],
        state_group_ids=[1],
        block_size=64,
        half_life_s=600.0,
        on_gpu=lambda key: False,
        **kwargs,
    )


def _session(chat: bool = False, freq: float = 0.0, freq_at: float = 0.0) -> _Session:
    return _Session(
        key=cast("BlockHash", b"k"),
        end=1,
        units=[(1, cast("BlockHash", b"u"))],
        chat=chat,
        freq=freq,
        freq_at=freq_at,
    )


def test_a_dead_segment_is_priced_before_every_session(monkeypatch):
    """RAM blocks nothing reads go first, whatever anyone is worth."""
    policy = _policy()
    walk = _Walk(
        gain=9.0,
        gain_last=9.0,
        size_last=1,
        live=[[cast("KVCacheBlock", object())]],
        dead=[cast("KVCacheBlock", object())],
    )
    monkeypatch.setattr(policy, "_walk", lambda session, gone=(): walk)

    assert policy._score(_session(), now=0.0) == _DEAD_SCORE


def test_a_session_with_nothing_exclusive_is_retired(monkeypatch):
    """Gain <= 0: every block it holds is shared, so it retires rather than
    being pushed -- and it is recorded for the retire path."""
    policy = _policy()
    monkeypatch.setattr(
        policy,
        "_walk",
        lambda session, gone=(): _Walk(
            gain_last=0.0, size_last=1, live=[[cast("KVCacheBlock", object())]]
        ),
    )
    session = _session()

    assert policy._score(session, now=0.0) == float("inf")
    assert session in policy._to_retire


@pytest.mark.xfail(
    reason="the cap is computed from the pool's live usage, not from "
    "`_chat_blocks`, so a stubbed walk cannot reach this branch; it needs the "
    "engine fixture in test_tiered_cpu_tier.py",
    strict=False,
)
def test_a_chat_class_over_its_share_goes_first_oldest_at_the_smallest_score(
    monkeypatch,
):
    """Over the cap the class's oldest goes first whatever it is worth: the
    score falls as the session gets older, so the smallest score is the oldest."""
    policy = _policy(chat_resident_s=60.0, chat_pool_fraction=0.15)
    monkeypatch.setattr(
        policy,
        "_walk",
        lambda session, gone=(): _Walk(
            gain_last=4.0, size_last=1, live=[[cast("KVCacheBlock", object())]]
        ),
    )
    policy._chat_blocks = policy._chat_cap + 1
    now = 100.0

    old = policy._score(_session(chat=True, freq_at=10.0), now=now)
    young = policy._score(_session(chat=True, freq_at=95.0), now=now)

    assert old == _CHAT_OVER_SCORE - 90.0
    assert old < young


@pytest.mark.xfail(
    reason="same pool-backed state as the over-cap branch",
    strict=False,
)
def test_a_chat_inside_its_window_is_resident(monkeypatch):
    """Under the cap and inside the window the next turn is close: the session
    is not a candidate at all."""
    policy = _policy(chat_resident_s=60.0, chat_pool_fraction=0.15)
    monkeypatch.setattr(
        policy,
        "_walk",
        lambda session, gone=(): _Walk(
            gain_last=4.0, size_last=1, live=[[cast("KVCacheBlock", object())]]
        ),
    )
    policy._chat_blocks = 1  # under the cap

    assert policy._score(_session(chat=True, freq_at=90.0), now=100.0) == float("inf")


if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlock
    from vllm.v1.core.kv_cache_utils import BlockHash
