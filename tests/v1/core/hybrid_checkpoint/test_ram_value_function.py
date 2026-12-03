# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G2.1 (plan v13): one value function for RAM eviction.

The rule that replaces `ram_ladder_ranking = fixed | safe | expected` and the
two-regime "idle sessions first, then tails" split: value every candidate in
seconds of future recompute avoided per block freed, and free the cheapest.

    value(segment of session s) = stamp(s)
                                  + (1 + freq(s)) * seconds(segment)
                                                     / blocks(segment)

A session's whole self is the deepest segment of that rule -- an idle session
has one segment, so "kill idle sessions first" falls out of the rule instead
of being special-cased -- and freeing the tail makes the segment below it the
tail, so the two regimes were always one rule read at different depths
(`_scored`, `_take_sessions`). Nothing is scored by a predicted chance of a
cut: the `expected` mode's estimate was miscalibrated (its own audit found
bucket 0.1 cut about 90% of the time), so the knob, the three modes, the
estimate and the counter and metric that exported it are gone.

The ladder itself stays: `tiered.py` still keeps a rung per doubling stretch
back from a session's end, so a session that loses its tail resumes at a rung
rather than from the start (`tests/v1/hybrid_gpu/test_checkpoint_ladder.py`).
What goes is only the ranking of its points against each other by mode.
"""

import inspect

import pytest

from vllm.v1.simple_kv_offload import ram_policy
from vllm.v1.simple_kv_offload.ram_policy import RamGreedyDualSizeFrequency

pytestmark = pytest.mark.cpu_test


def test_the_ranking_knob_is_gone() -> None:
    """One rule, not three policies."""
    assert (
        "ladder_ranking"
        not in inspect.signature(RamGreedyDualSizeFrequency.__init__).parameters
    )
    assert (
        "may_drop_point"
        not in inspect.signature(RamGreedyDualSizeFrequency.__init__).parameters
    )
    assert not hasattr(RamGreedyDualSizeFrequency, "ladder_ranking")
    assert not hasattr(RamGreedyDualSizeFrequency, "ladder_p")
    assert not hasattr(RamGreedyDualSizeFrequency, "take_dropped_points")


def test_the_connector_no_longer_takes_the_ranking() -> None:
    from vllm.v1.simple_kv_offload.tiered import TieredCPUOffloadScheduler

    assert (
        "ram_ladder_ranking"
        not in inspect.signature(TieredCPUOffloadScheduler.__init__).parameters
    )
    assert not hasattr(TieredCPUOffloadScheduler, "_may_drop_point")
    assert not hasattr(TieredCPUOffloadScheduler, "_drain_dropped_points")


def test_no_predicted_chance_of_a_cut_is_scored() -> None:
    """The `expected` mode's estimate, the counter that calibrated it and the
    metric that exported it go with the mode."""
    assert not hasattr(ram_policy._Session, "p_cut")
    assert not hasattr(ram_policy._Session, "rungs")
    assert not hasattr(ram_policy, "_safe_drops")
    assert not hasattr(ram_policy, "_expected_recompute")
    source = inspect.getsource(ram_policy)
    for gone in ("ladder_ranking", "p_cut", "_safe_drops", "_RATE_WINDOW_S"):
        assert gone not in source.replace(f"`{gone}`", ""), gone


def test_the_ranking_metrics_are_gone() -> None:
    from vllm.v1.simple_kv_offload.metrics import TieredMetricName

    assert not hasattr(TieredMetricName, "LADDER_P")


def test_the_one_value_function_is_documented_in_the_policy() -> None:
    """The rule the file states is the rule the code applies: a candidate's
    cost is the aging stamp plus its frequency times seconds per block."""
    source = inspect.getsource(RamGreedyDualSizeFrequency._scored)
    assert "walk.gain_last" in source
    assert "walk.size_last" in source
    assert "_freq(session, now)" in source
    assert "session.stamp" in source


def test_the_denominator_is_the_span_the_gain_measures() -> None:
    """C7's open question, closed: `gain` and `size` come from the *same* walk.

    `value = stamp + (1+freq) * walk.gain_last / walk.size_last`, where
    `gain_last` is `cost.seconds(group_ids, low, reach)` -- the prefill of the
    span the walk would evict -- and `size_last` is the blocks that same span
    holds. So the quotient is seconds-per-block-freed, not "prefill of the whole
    prefix over a handful of state blocks", which would make a long session look
    cheap to keep and evict the wrong thing.
    """
    source = inspect.getsource(RamGreedyDualSizeFrequency._walk)
    # The gain and the size are accumulated in the same walk over the same span.
    assert "walk.gain_last = self.cost.seconds(self.group_ids, low, reach)" in source
    assert "walk.size_last += held" in source
    scored = inspect.getsource(RamGreedyDualSizeFrequency._scored)
    assert "walk.gain_last / max(" in scored and "walk.size_last" in scored
    # A unit's blocks are not counted twice: the walk adds the blocks it would
    # free, not the state blocks alone.
    assert "blocks" not in scored.split("value =")[1].split("return")[0]
