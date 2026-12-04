# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill cost model of GreedyDual-Size eviction (plan v13, G1).

The model is a marginal cost per token that is a polynomial in the token's
position, at most quadratic; `seconds(a, b)` is its integral, so a unit's
gain is the sum of what its groups would cost to prefill again. The pair the
connector shipped first, `(d, e)`, is the quadratic-free case and must keep
its exact numbers: every existing configuration is written that way.
"""

import math

import pytest

from vllm.config.cache import CacheConfig
from vllm.utils.hashing import sha256
from vllm.v1.core.hybrid_checkpoint.cost import (
    MAX_DEGREE,
    PrefillCostModel,
    PrefillCosts,
    costs_from_polynomial,
    fit_prefill_cost,
)
from vllm.v1.core.kv_cache_utils import init_none_hash

from .utils import make_hybrid_scheduler, tiered_cpu_connector

# Production's fitted pair, and a depth slope steeper than the linear model.
PAIR = (7.4893e-04, 6.4382e-04)
QUADRATIC = (1.0e-03, 2.0e-06, 1.0e-11)


def simpson_seconds(
    model: PrefillCostModel, a: int, b: int, steps: int = 2000
) -> float:
    """The integral of `marginal` over `[a, b]` (exact for a cubic, which is
    what `seconds` is analytically when c2 is set)."""
    assert steps % 2 == 0
    h = (b - a) / steps
    total = model.marginal(a) + model.marginal(b)
    for i in range(1, steps):
        total += model.marginal(a + i * h) * (4 if i % 2 else 2)
    return total * h / 3


def test_seconds_is_the_integral_of_marginal() -> None:
    model = PrefillCostModel(QUADRATIC)
    for a, b in ((0, 1600), (1600, 3200), (0, 120_000), (40_000, 41_600)):
        assert model.seconds(a, b) == pytest.approx(
            simpson_seconds(model, a, b), rel=1e-9
        )


def test_the_pair_form_keeps_its_numbers() -> None:
    """`(d, e)` must mean exactly what it meant before the polynomial:
    `d * (b - a) + e * (b^2 - a^2) / 2e5`."""
    model = PrefillCostModel.from_pair(*PAIR)
    for a, b in ((0, 1600), (0, 120_000), (120_000, 121_600), (0, 262_144)):
        expected = PAIR[0] * (b - a) + PAIR[1] * (b * b - a * a) / 2e5
        assert model.seconds(a, b) == pytest.approx(expected, rel=1e-12)
    # ...and it is the quadratic-free case: no c2, and c1 = e / 1e5.
    assert model.coefficient(2) == 0.0
    assert model.coefficient(1) == pytest.approx(PAIR[1] / 1e5)


def test_the_cost_and_its_slope_grow_with_depth() -> None:
    for model in (PrefillCostModel.from_pair(*PAIR), PrefillCostModel(QUADRATIC)):
        positions = (0, 1600, 32_000, 120_000, 200_000)
        costs = [model.seconds(0, p) for p in positions]
        slopes = [model.marginal(p) for p in positions]
        assert costs == sorted(costs)
        assert slopes == sorted(slopes)
        assert slopes[0] > 0
    # An empty or reversed span costs nothing.
    model = PrefillCostModel(QUADRATIC)
    assert model.seconds(1600, 1600) == 0.0
    assert model.seconds(3200, 1600) == 0.0


def test_a_reload_cost_scales_with_the_span() -> None:
    model = PrefillCostModel(QUADRATIC, reload_per_token=6.8852e-06)
    assert model.reload_seconds(0, 1600) == pytest.approx(1600 * 6.8852e-06)
    assert model.reload_seconds(3200, 1600) == 0.0
    # Without one, a reload is not priced at all (the caller prefills instead).
    without = PrefillCostModel(QUADRATIC)
    assert without.reload_per_token is None
    with pytest.raises(ValueError, match="reload cost is unavailable"):
        without.reload_seconds(0, 1600)


@pytest.mark.parametrize(
    "coefficients",
    [
        (),  # empty
        (1.0, 2.0, 3.0, 4.0),  # above the degree cap
        (-1.0, 1.0),  # c0 < 0
        (1.0, -1.0),  # a slope that falls with depth
        (1.0, 1.0, -1.0),  # the same, quadratic
    ],
)
def test_a_model_that_is_not_increasing_is_refused(coefficients) -> None:
    with pytest.raises(ValueError, match="prefill cost"):
        PrefillCostModel(coefficients)
    # The degree cap (`MAX_DEGREE`) is what keeps `seconds` a cubic in the
    # span's end; above it the model refuses rather than guess.
    assert MAX_DEGREE == 2


def test_a_negative_reload_cost_is_refused() -> None:
    with pytest.raises(ValueError, match="reload_per_token"):
        PrefillCostModel((1.0,), reload_per_token=-1.0)


def test_the_config_refuses_coefficients_the_model_refuses() -> None:
    accepted = CacheConfig(
        prefix_cache_eviction="gdsf",
        mamba_frontier_checkpoint=True,
        prefill_cost_coefficients=PAIR,
    )
    assert accepted.prefill_cost_coefficients == PAIR
    # (d, e, r): the reload cost is part of the pair form.
    CacheConfig(
        prefix_cache_eviction="gdsf",
        mamba_frontier_checkpoint=True,
        prefill_cost_coefficients=(*PAIR, 6.8852e-06),
    )
    for bad in ((0.0, 1.0), (-1.0, 1.0), (1.0,), (1.0, 2.0, 3.0, 4.0)):
        with pytest.raises(ValueError, match="prefill_cost_coefficients"):
            CacheConfig(
                prefix_cache_eviction="gdsf",
                mamba_frontier_checkpoint=True,
                prefill_cost_coefficients=bad,
            )


def test_a_group_may_cost_nothing() -> None:
    """A *group* of a per-group model may be free (an all-zero model): the
    cost that must exist is the whole span's, which the configuration checks."""
    free = PrefillCostModel((0.0, 0.0))
    assert free.seconds(0, 120_000) == 0.0
    assert free.marginal(120_000) == 0.0


def test_the_two_forms_agree_when_the_groups_sum_to_the_total() -> None:
    """The CPU gate's per-group clause: a per-group model whose groups sum to
    the whole-span model values a unit exactly as the total form does."""
    total = PrefillCostModel(QUADRATIC)
    groups = (0, 1, 2, 3)
    scaled = tuple(c / len(groups) for c in QUADRATIC)
    by_group = {group: PrefillCostModel(scaled) for group in groups}
    per_group = PrefillCosts(by_group=by_group, default=PrefillCostModel((0.0,)))
    scalar = PrefillCosts(total=total)
    for a, b in ((0, 1600), (0, 120_000), (40_000, 41_600)):
        assert per_group.seconds(groups, a, b) == pytest.approx(
            scalar.seconds(groups, a, b), rel=1e-12
        )
    # The whole-span form is applied once, whatever groups the unit spans.
    assert scalar.seconds((0,), 0, 1600) == scalar.seconds(groups, 0, 1600)
    # Empty and reversed spans cost nothing in either form.
    assert per_group.seconds(groups, 1600, 1600) == 0.0
    assert scalar.seconds(groups, 3200, 1600) == 0.0


def test_a_per_group_model_reads_the_group_it_names() -> None:
    attention = PrefillCostModel.from_pair(*PAIR)
    recurrent = PrefillCostModel((1e-05,))
    costs = PrefillCosts(by_group={0: attention}, default=recurrent)
    assert costs.for_group(0) is attention
    assert costs.for_group(1) is recurrent
    assert costs.seconds((0, 1), 0, 1600) == pytest.approx(
        attention.seconds(0, 1600) + recurrent.seconds(0, 1600)
    )


def test_the_forms_themselves_are_refused_when_inconsistent() -> None:
    model = PrefillCostModel((1.0,))
    with pytest.raises(ValueError, match="either one model"):
        PrefillCosts()
    with pytest.raises(ValueError, match="either one model"):
        PrefillCosts(total=model, by_group={0: model}, default=model)
    with pytest.raises(ValueError, match="default model"):
        PrefillCosts(by_group={0: model})
    with pytest.raises(ValueError, match="reload cost"):
        PrefillCosts(
            by_group={0: PrefillCostModel((1.0,), reload_per_token=1e-06)},
            default=PrefillCostModel((1.0,)),
        )


def test_the_fitted_pair_costs_what_the_engine_measured() -> None:
    """A loose sanity check on the numbers the flags ship with: the pair
    implies about 136 s to prefill 120k tokens (the figure the memory note
    records from the fit)."""
    model = PrefillCostModel.from_pair(*PAIR)
    assert model.seconds(0, 120_000) == pytest.approx(136.2, abs=1.0)
    assert math.isclose(model.marginal(0), PAIR[0], rel_tol=1e-12)


# --- the configured forms (G1.3) -------------------------------------------


def test_the_configuration_forms_the_costs_it_asks_for() -> None:
    """`prefill_cost_coefficients` stays the alias of the whole-span pair;
    `prefill_cost_polynomial` is the per-group form."""
    pair = costs_from_polynomial(None, PAIR)
    assert pair is not None and pair.total is not None
    assert pair.for_group(3).coefficients == pytest.approx((PAIR[0], PAIR[1] / 1e5))
    assert costs_from_polynomial(None, None) is None
    with_reload = costs_from_polynomial(None, (*PAIR, 6.8852e-06))
    assert with_reload.total.reload_per_token == pytest.approx(6.8852e-06)

    # The per-group form takes the polynomial's own coefficients (c0, c1[, c2]
    # seconds per token), not the pair's `e`-per-100k-tokens spelling.
    per_group = costs_from_polynomial(
        {"default": [1e-05], "0": list(PAIR), "2": [0.0, 0.0]}
    )
    assert per_group is not None
    assert per_group.for_group(0).coefficients == pytest.approx(tuple(PAIR))
    assert per_group.for_group(1).coefficients == (1e-05,)
    assert per_group.for_group(2).seconds(0, 1600) == 0.0


def test_a_per_group_form_collapses_to_the_sum_of_its_groups() -> None:
    per_group = costs_from_polynomial({"default": [1e-05], "0": [2e-05], "1": [0.0]})
    # Groups 0 (2e-05) and 2 (the default, 1e-05); group 1 is free.
    assert per_group.over((0, 2)).coefficients == pytest.approx((3e-05,))
    assert per_group.over((0, 1)).coefficients == pytest.approx((2e-05,))
    # ...and the whole-span form is already collapsed.
    whole = costs_from_polynomial(None, PAIR)
    assert whole.over((0, 1)) == whole.total


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"0": [1e-05]}, "default"),  # no default for the unnamed groups
        ({"default": [1e-05], "attention": [1e-05]}, "group"),  # not an index
        ({"default": [-1e-05]}, "prefill cost"),  # negative
        ({"default": [1e-05, 1e-05, 1e-05, 1e-05]}, "prefill cost"),  # degree
    ],
)
def test_a_polynomial_the_model_refuses_is_refused(bad, match) -> None:
    with pytest.raises(ValueError, match=match):
        costs_from_polynomial(bad)


def test_the_two_forms_are_one_choice() -> None:
    with pytest.raises(ValueError, match="not both"):
        costs_from_polynomial({"default": [1e-05]}, PAIR)
    with pytest.raises(ValueError, match="not both"):
        CacheConfig(
            prefix_cache_eviction="gdsf",
            mamba_frontier_checkpoint=True,
            prefill_cost_polynomial={"default": [1e-05]},
            prefill_cost_coefficients=PAIR,
        )


def test_the_config_accepts_the_per_group_form_and_refuses_a_free_one() -> None:
    accepted = CacheConfig(
        prefix_cache_eviction="gdsf",
        mamba_frontier_checkpoint=True,
        prefill_cost_polynomial={
            "default": [1e-05],
            "0": [PAIR[0], 0.0],
            "1": [0.0, 0.0],
        },
    )
    assert accepted.prefill_cost_polynomial["1"] == [0.0, 0.0]
    # Every group free: GDS would order by nothing.
    with pytest.raises(ValueError, match="at least one group"):
        CacheConfig(
            prefix_cache_eviction="gdsf",
            mamba_frontier_checkpoint=True,
            prefill_cost_polynomial={"default": [0.0, 0.0]},
        )
    with pytest.raises(ValueError, match="prefill_cost_polynomial"):
        CacheConfig(
            prefix_cache_eviction="gdsf",
            mamba_frontier_checkpoint=True,
            prefill_cost_polynomial={"default": [1e-05, -1e-05]},
        )
    # And the older form still satisfies the requirement on its own.
    CacheConfig(
        prefix_cache_eviction="gdsf",
        mamba_frontier_checkpoint=True,
        prefill_cost_coefficients=PAIR,
    )


# --- the tolerance gate (plan v13, G1) -------------------------------------
#
# "Predicted `seconds(a, b)` within a pre-declared tolerance of measured
# prefill at 3 depths." The measurements are the project's own cold-prefill
# records for this rig (Qwen3.8-27B on 2x RTX 3090, 200 W): 1,342 tok/s at
# 8k, 1,247 at 32k, 884 at 160k. The synthetic engines in tests/v1/hybrid_gpu
# cannot serve as the reference -- their harness says so itself
# ("production's fit ... it only ranks sessions, so any model's tests can
# share it") -- so the reference is the recorded prefill, and this runs
# wherever those numbers are read.
#
# The pre-declared band is 40%, about twice the widest deviation observed
# below. It is wide enough to survive a re-fit and narrow enough to catch the
# failure this gate exists for: a polynomial whose *slope* is wrong (a pair
# written into the per-group form is 1e5 times too steep, and predicts
# millions of seconds at 160k).
MEASURED_PREFILL_TOK_S = {8_192: 1342.0, 32_768: 1247.0, 163_840: 884.0}
TOLERANCE = 0.40


@pytest.mark.parametrize(
    "tokens,measured_tok_s", sorted(MEASURED_PREFILL_TOK_S.items())
)
def test_the_model_is_within_tolerance_of_measured_prefill(
    tokens, measured_tok_s
) -> None:
    model = PrefillCostModel.from_pair(*PAIR)
    predicted_tok_s = tokens / model.seconds(0, tokens)
    deviation = predicted_tok_s / measured_tok_s - 1.0
    # Recorded, not asserted: the sign and size of the deviation is the
    # calibration note (the model is conservative at every depth, most at the
    # deepest: its depth term is steeper than the engine's measured curve).
    assert abs(deviation) <= TOLERANCE, (
        f"at {tokens} tokens the model predicts {predicted_tok_s:.0f} tok/s "
        f"against {measured_tok_s:.0f} measured ({deviation:+.0%})"
    )


def test_a_pair_in_the_per_group_form_is_caught() -> None:
    """The misconfiguration this gate is for: the pair's `e` means "per
    100,000 tokens of position", the per-group form's `c1` is per token, so
    the pair copied into it is a million-fold steeper and misses every depth
    by orders of magnitude."""
    wrong = PrefillCostModel((PAIR[0], PAIR[1]))
    correct = PrefillCostModel.from_pair(*PAIR)
    at = 32_768
    assert wrong.seconds(0, at) > 200 * correct.seconds(0, at)
    predicted_tok_s = at / wrong.seconds(0, at)
    assert predicted_tok_s < 0.01 * MEASURED_PREFILL_TOK_S[at]


# --- the plumbing gate (plan v13, G1) --------------------------------------
#
# The unit tests above cover the model; these two cover the wire between a
# configuration and the policy that consumes it -- the failure they exist for
# is a flag that parses and validates but never reaches `_gain`, which no
# test of the model alone can see. Both sides are checked: the GPU prefix
# cache's GreedyDual-Size eviction, and the tiered connector's RAM policy,
# which are fed by different paths (CacheConfig, and the connector's
# `kv_connector_extra_config`).


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def _hybrid_scheduler(**kwargs):
    return make_hybrid_scheduler(
        block_size=64,
        num_blocks=90,
        max_num_batched_tokens=256,
        ring=0,
        hash_block_size=64,
        prefix_match_unit=None,
        **kwargs,
    )


def test_the_pair_reaches_the_gpu_eviction_policy() -> None:
    scheduler = _hybrid_scheduler(
        prefix_cache_eviction="gdsf",
        mamba_frontier_checkpoint=True,
        prefill_cost_coefficients=PAIR,
    )
    policy = scheduler.mamba_checkpoints.eviction
    assert policy is not None
    assert policy.cost.total is not None  # the whole-span form
    assert policy.cost.for_group(0) is policy.cost.for_group(7)
    assert policy.cost.seconds(policy.every, 0, 1600) == pytest.approx(
        PrefillCostModel.from_pair(*PAIR).seconds(0, 1600)
    )


def test_the_polynomial_reaches_the_gpu_eviction_policy() -> None:
    polynomial = {"default": [1e-05], "0": [PAIR[0], 0.0]}
    scheduler = _hybrid_scheduler(
        prefix_cache_eviction="gdsf",
        mamba_frontier_checkpoint=True,
        prefill_cost_polynomial=polynomial,
    )
    policy = scheduler.mamba_checkpoints.eviction
    assert policy is not None
    assert policy.cost.total is None  # the per-group form, not an alias
    assert policy.cost.for_group(0).coefficients == pytest.approx((PAIR[0], 0.0))
    assert policy.cost.for_group(3).coefficients == (1e-05,)
    # The unit's gain is the groups summed, over every cacheable group: the
    # attention group's own model plus the default once for each other one.
    groups = list(policy.every)
    others = [g for g in groups if g != 0]
    assert others, "the test model must have more than one cacheable group"
    assert policy.cost.seconds(groups, 0, 1600) == pytest.approx(
        PAIR[0] * 1600 + 1e-05 * 1600 * len(others)
    )


def test_the_polynomial_reaches_the_ram_policy() -> None:
    """The other wire: the connector's `extra_config`, which is how the
    production manifests configure this."""
    scheduler = _hybrid_scheduler(
        kv_transfer_config=tiered_cpu_connector(
            64,
            ram_eviction="gdsf",
            prefill_cost_polynomial={"default": [2e-05], "0": [3e-05]},
        ),
    )
    manager = scheduler.connector.scheduler_manager
    cost = manager.ram_policy.cost
    assert cost.total is None
    assert cost.for_group(0).coefficients == (3e-05,)
    assert cost.for_group(1).coefficients == (2e-05,)
    groups = list(manager.ram_policy.group_ids)
    others = [g for g in groups if g != 0]
    assert others, "the test model must have more than one cacheable group"
    assert cost.seconds(groups, 0, 1600) == pytest.approx(
        3e-05 * 1600 + 2e-05 * 1600 * len(others)
    )


# --- startup calibration (plan: prefill-cost-calibration, P1) -----------------

DEPTHS = (4_000, 12_000, 40_000, 100_000, 190_000)


def _curve(c0: float, c1: float) -> list[tuple[int, float]]:
    """A curve in the model's own units: `c0*p + c1*p**2/2` seconds, i.e. the
    integral `PrefillCostModel` defines (the `c1 = e/1e5` of `from_pair`)."""
    return [(d, c0 * d + c1 * d * d / 2.0) for d in DEPTHS]


def test_a_linear_curve_fits_its_own_coefficients():
    """The fit must recover what the model can represent, or the default it
    replaces is better than the measurement."""
    fit = fit_prefill_cost(_curve(7.4893e-04, 6.4382e-09))
    assert fit.coefficients[0] == pytest.approx(7.4893e-04, rel=1e-6)
    assert len(fit.coefficients) == 2
    assert fit.coefficients[1] == pytest.approx(6.4382e-09, rel=1e-6)
    assert fit.rmse_s < 1e-9
    assert fit.r2 == pytest.approx(1.0, abs=1e-9)


def test_noise_does_not_buy_a_quadratic():
    """A genuinely linear curve with measurement noise must not grow
    curvature: the extra term only stays if it earns its place."""
    noisy = [
        (d, t * (1.0 + 0.01 * (1 if i % 2 else -1)))
        for i, (d, t) in enumerate(_curve(7.4893e-04, 0.0))
    ]
    fit = fit_prefill_cost(noisy)
    # One or two terms, but never a curvature the curve does not have.
    assert len(fit.coefficients) <= 2
    assert fit.worst_error() < 3.0
    assert fit.r2 > 0.999


def test_a_curve_that_saturates_is_fitted_as_what_it_is():
    """A concave (attention-saturating) curve is still monotonic, so it is
    fitted rather than refused -- with honest residuals, which are the
    operator's evidence that the model is only an approximation."""
    saturating = [(d, 2.0e-3 * d**0.85) for d in DEPTHS]
    fit = fit_prefill_cost(saturating)
    assert all(c >= 0 for c in fit.coefficients)
    assert fit.rmse_s > 0
    assert "RMSE" in fit.report()


def test_a_curve_that_falls_is_refused():
    """Prefill cost cannot fall with depth. A measurement that does is noise or
    a broken timing, and fitting it would put a wrong slope under the ranking."""
    points = [(4_000, 0.05), (40_000, 0.30), (100_000, 0.20)]
    with pytest.raises(ValueError, match="fell as the depth grew"):
        fit_prefill_cost(points)


def test_too_few_points_is_refused():
    with pytest.raises(ValueError, match="at least three depths"):
        fit_prefill_cost([(4_000, 0.01), (40_000, 0.02)])


def test_the_printed_block_round_trips_into_the_flag():
    """The whole point of printing is that the next run can pin the fit, so the
    command must reproduce the same model."""
    import json

    import regex as re

    fit = fit_prefill_cost(_curve(7.4893e-04, 6.4382e-09))
    report = fit.report(elapsed_s=2.5, recurrent_groups=(1, 2))
    match = re.search(r"--prefill-cost-polynomial '(\{.*\})'", report)
    assert match, report
    polynomial = json.loads(match.group(1))
    assert polynomial["default"] == [float(c) for c in fit.coefficients]
    assert polynomial["1"] == [0.0] and polynomial["2"] == [0.0]
    # The total is what is applied; the recurrent groups carry explicit zeros.
    costs = costs_from_polynomial({"default": polynomial["default"]})
    assert costs is not None
    assert costs.for_group(0).coefficients == tuple(polynomial["default"])


def test_a_marginal_curve_fits_the_model_without_an_integral():
    """A forward pass measures a *rate*: N new tokens attending to a context of
    p cost a per-token time at p. Fitting `(1, p)` recovers the model's `c0, c1`
    directly, which is what the calibration sweeps."""
    c0, c1 = 7.4893e-04, 6.4382e-09
    points = [(p, c0 + c1 * p) for p in DEPTHS]
    fit = fit_prefill_cost(points, marginal=True)
    assert fit.coefficients[0] == pytest.approx(c0, rel=1e-6)
    assert fit.coefficients[1] == pytest.approx(c1, rel=1e-6)
    assert fit.rmse_s < 1e-12


def test_the_measured_polynomial_replaces_the_policy_model():
    """P3: the calibration's polynomial reaches the eviction policy before the
    first eviction, and the recurrent groups are named as zero rather than
    silently charged attention cost."""
    # gdsf needs a cost model; the shipped pair is what an unconfigured run has.
    connector = tiered_cpu_connector(
        40, ram_eviction="gdsf", prefill_cost_polynomial={"default": [*PAIR]}
    )
    engine = make_hybrid_scheduler(kv_transfer_config=connector, num_blocks=40)
    # `make_hybrid_scheduler` returns the scheduler itself.
    tier = engine.connector.scheduler_manager  # type: ignore[attr-defined]
    assert tier.ram_policy is not None
    measured = {"default": [1.1e-3, 8.0e-9]}
    assert tier.set_prefill_polynomial(measured) is True
    assert tier._costs.for_group(0).coefficients == (1.1e-3, 8.0e-9)
    assert tier.ram_policy.cost.for_group(0).coefficients == (1.1e-3, 8.0e-9)
    for gid in tier.mamba_gids:
        assert tier._costs.for_group(gid).coefficients == (0.0,)


def test_calibration_is_skipped_when_the_operator_passed_coefficients():
    """Explicit coefficients always win: the recovery path must never be
    overridden by a measurement."""
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.tiered_cpu_offload_connector import (  # noqa: E501
        TieredCPUOffloadConnector,
    )

    def fake(**cache):
        return SimpleNamespace(
            _vllm_config=SimpleNamespace(cache_config=SimpleNamespace(**cache))
        )

    both = dict(prefill_cost_polynomial=None, prefill_cost_coefficients=None)
    assert TieredCPUOffloadConnector.needs_prefill_calibration(fake(**both)) is True
    assert (
        TieredCPUOffloadConnector.needs_prefill_calibration(
            fake(
                prefill_cost_polynomial={"default": [1e-3]},
                prefill_cost_coefficients=None,
            )
        )
        is False
    )
    assert (
        TieredCPUOffloadConnector.needs_prefill_calibration(
            fake(prefill_cost_polynomial=None, prefill_cost_coefficients=(1e-3, 1e-9))
        )
        is False
    )
