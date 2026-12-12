# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The value function's arithmetic, checked numerically.

The suite used to assert only shapes (hasattr, signatures, source text), so a
`*`/`/` swap in the score changed nothing that any test could see.
"""

import types
from typing import TYPE_CHECKING, cast

import pytest

from vllm.v1.simple_kv_offload.ram_policy import (
    RamGreedyDualSizeFrequency,
    _Session,
    _Walk,
)

pytestmark = pytest.mark.cpu_test


def _policy() -> RamGreedyDualSizeFrequency:
    return RamGreedyDualSizeFrequency(
        types.SimpleNamespace(num_gpu_blocks=100),
        cost=None,
        page_group_ids=[0],
        state_group_ids=[1],
        block_size=64,
        half_life_s=600.0,
        on_gpu=lambda key: False,
    )


def _session(*, stamp: float, freq: float, key: "BlockHash | None" = None) -> _Session:
    return _Session(
        key=key if key is not None else cast("BlockHash", b"k"),
        end=1,
        units=[(1, cast("BlockHash", b"u"))],
        stamp=stamp,
        freq=freq,
        freq_at=0.0,
    )


def _walk(*, gain_last: float, size_last: int) -> _Walk:
    return _Walk(
        gain=gain_last,
        gain_last=gain_last,
        size_last=size_last,
        live=[[cast("KVCacheBlock", object())]],
    )


def test_the_score_is_stamp_plus_frequency_weighted_gain_per_block(monkeypatch):
    """`stamp + (1 + f) * gain_last / size_last` -- the whole ranking in one
    line. Swapping the multiply and the divide changes the result by an order
    of magnitude and must turn this test red."""
    policy = _policy()
    monkeypatch.setattr(
        policy, "_walk", lambda session, gone=(): _walk(gain_last=2.0, size_last=4)
    )

    score = policy._score(_session(stamp=3.0, freq=1.0), now=0.0)

    assert score == pytest.approx(3.0 + (1.0 + 1.0) * 2.0 / 4)


def test_the_higher_value_session_is_evicted_last(monkeypatch):
    """Same stamp, different value: the cheaper session goes first."""
    policy = _policy()
    now = 0.0
    cheap = _session(stamp=1.0, freq=0.0, key=cast("BlockHash", b"cheap"))
    dear = _session(stamp=1.0, freq=0.0, key=cast("BlockHash", b"dear"))

    walks = {
        cheap.key: _walk(gain_last=2.0, size_last=4),
        dear.key: _walk(gain_last=8.0, size_last=2),
    }
    monkeypatch.setattr(policy, "_walk", lambda session, gone=(): walks[session.key])

    assert policy._score(cheap, now=now) < policy._score(dear, now=now)


if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlock
    from vllm.v1.core.kv_cache_utils import BlockHash
