# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration that would silently disable what it asks for is rejected."""

import types

import pytest

from vllm.config import CacheConfig
from vllm.v1.simple_kv_offload.ram_policy import RamGreedyDualSizeFrequency

pytestmark = pytest.mark.cpu_test


def _policy(**kwargs):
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


def test_residency_without_a_share_is_turned_off_not_left_in_name_only():
    """`_chat_cap = fraction * blocks`, so a zero fraction makes the cap zero:
    the class would be permanently over it and first to die. A zero fraction
    means "no chat class", so the residency window is forced to zero instead of
    being kept on the books."""
    from_off = _policy(chat_resident_s=60.0, chat_pool_fraction=0.0)
    assert from_off.chat_resident_s == 0.0

    # The same request with a share keeps its window.
    assert (
        _policy(chat_resident_s=60.0, chat_pool_fraction=0.15).chat_resident_s == 60.0
    )
    # And no residency with no share is the documented "off" state.
    assert _policy(chat_resident_s=0.0, chat_pool_fraction=0.0).chat_resident_s == 0.0


def test_frequency_half_life_outside_a_gds_policy_is_refused():
    """The half-life only affects the gds scorers; under any other policy it
    would be silently ignored."""
    CacheConfig(prefix_cache_eviction="lru")  # the default is fine

    with pytest.raises(ValueError, match="only used by"):
        CacheConfig(
            prefix_cache_eviction="lru",
            prefix_cache_frequency_half_life_seconds=300.0,
        )
