# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill cost that GreedyDual-Size eviction saves by keeping a unit."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

# A marginal cost at most quadratic in the token's position, i.e. c0, c1[, c2].
MAX_DEGREE = 2


@dataclass(frozen=True, slots=True)
class PrefillCostModel:
    """Seconds to prefill positions `[a, b)`.

    The marginal cost of the token at position `p` is a polynomial in `p`, at
    most quadratic: `c0 + c1 * p + c2 * p ** 2` seconds per token. `seconds`
    is its integral over `[a, b)`:

        (b - a) * c0 + (b^2 - a^2) / 2 * c1 + (b^3 - a^3) / 3 * c2

    Prefill cost grows with position for two reasons: every attention token
    attends to every earlier one, and a hybrid model's recurrent groups add
    their own share. The depth term is where the measurements disagreed with
    the first, linear model (a quarter-scale tolerance gate against measured
    prefill is what catches a wrong slope), which is why one more degree is
    allowed than that model needed.

    `coefficients` is `c0, c1[, c2]` in seconds per token. `from_pair` writes
    the pair this model shipped as first: `(d, e)` is `d` seconds per token
    plus `e` seconds per token per 100,000 tokens of context, i.e. the
    quadratic-free `c1 = e / 1e5`, so a configuration written that way keeps
    its exact meaning.

    With a slower KV tier under the GPU pool (a KV connector's CPU pool),
    `reload_per_token` is the seconds per token to load a unit back from it
    instead; None prefills every evicted unit again.

    GreedyDual-Size ranks units by `stamp + gain / size` with `stamp` itself a
    past score, so scaling every coefficient by a constant does not change the
    eviction order; only their ratios matter.
    """

    coefficients: tuple[float, ...] = (0.0,)
    reload_per_token: float | None = None

    def __post_init__(self) -> None:
        coefficients = self.coefficients
        if not 1 <= len(coefficients) <= MAX_DEGREE + 1:
            raise ValueError(
                f"a prefill cost model takes 1 to {MAX_DEGREE + 1} coefficients "
                f"(c0, c1[, c2]), got {coefficients}"
            )
        if any(c < 0 for c in coefficients):
            # No negative term: the cost of a span must not fall as the span's
            # end moves deeper, or a deeper unit would look cheaper than a
            # shallower one and the order would be meaningless. (A group whose
            # prefill costs nothing may still be all zeros; a *total* model
            # that costs nothing is refused where it is configured, as it
            # would make the eviction order arbitrary.)
            raise ValueError(
                "prefill cost coefficients need c0, c1, c2 >= 0, "
                f"got {coefficients}"
            )
        if self.reload_per_token is not None and self.reload_per_token < 0:
            raise ValueError(
                f"reload_per_token needs >= 0, got {self.reload_per_token}"
            )

    @classmethod
    def from_pair(
        cls,
        per_token: float,
        per_token_per_100k: float,
        reload_per_token: float | None = None,
    ) -> "PrefillCostModel":
        """The `(d, e)` form: `d` seconds per token plus `e` seconds per token
        per 100,000 tokens of position."""
        return cls((per_token, per_token_per_100k / 1e5), reload_per_token)

    def coefficient(self, degree: int) -> float:
        """The coefficient of `p ** degree`, 0 beyond the model's degree."""
        return self.coefficients[degree] if degree < len(self.coefficients) else 0.0

    def marginal(self, position: int) -> float:
        """Seconds to prefill the single token at `position`."""
        return sum(
            self.coefficient(degree) * position**degree
            for degree in range(len(self.coefficients))
        )

    def seconds(self, a: int, b: int) -> float:
        """Seconds to prefill `[a, b)`: the integral of `marginal`."""
        if b <= a:
            return 0.0
        return sum(
            self.coefficient(degree) * (b ** (degree + 1) - a ** (degree + 1))
            / (degree + 1)
            for degree in range(len(self.coefficients))
        )

    def reload_seconds(self, a: int, b: int) -> float:
        assert self.reload_per_token is not None
        return max(0, b - a) * self.reload_per_token


@dataclass(frozen=True, slots=True)
class PrefillCosts:
    """What a unit's prefill costs, as one model for the whole span or as one
    per KV cache group.

    A hybrid model's groups do not cost the same per token: the attention
    group's cost grows with the position (every token attends to every earlier
    one) while a recurrent group's is close to flat, and which share dominates
    depends on the model and the depth. `total` is the form this shipped as
    first -- one model for a unit, whatever groups it spans, which is what an
    `(d, e)` configuration means. `by_group` names the models of individual
    groups, `default` covers the ones not named, and a unit's cost is the sum
    of `for_group` over the groups it spans.
    """

    total: PrefillCostModel | None = None
    by_group: Mapping[int, PrefillCostModel] | None = None
    default: PrefillCostModel | None = None

    def __post_init__(self) -> None:
        if (self.total is None) == (self.by_group is None):
            raise ValueError(
                "prefill costs are either one model for the whole span or one "
                f"per group, got total={self.total}, by_group={self.by_group}"
            )
        if self.by_group is not None and self.default is None:
            raise ValueError(
                "per-group prefill costs need a default model for the groups "
                "they do not name"
            )
        # A reload either exists for every group or for none: a unit's gain
        # switches from a prefill to a reload as a whole.
        rates = {model.reload_per_token for model in self.models()}
        if len(rates) > 1:
            raise ValueError(
                f"prefill costs disagree on the reload cost: {sorted(map(str, rates))}"
            )

    def models(self) -> set[PrefillCostModel]:
        """Every model this collection applies."""
        if self.total is not None:
            return {self.total}
        assert self.by_group is not None and self.default is not None
        return {*self.by_group.values(), self.default}

    @property
    def reload_per_token(self) -> float | None:
        return next(iter(self.models())).reload_per_token

    def for_group(self, group_id: int) -> PrefillCostModel:
        """The model of one group (the whole-span model if that is the form)."""
        if self.total is not None:
            return self.total
        assert self.by_group is not None and self.default is not None
        return self.by_group.get(group_id, self.default)

    def seconds(self, groups: Iterable[int], a: int, b: int) -> float:
        """Seconds to prefill `[a, b)` for every group in `groups`."""
        if b <= a:
            return 0.0
        if self.total is not None:
            return self.total.seconds(a, b)
        return sum(self.for_group(group_id).seconds(a, b) for group_id in groups)

    def reload_seconds(self, groups: Iterable[int], a: int, b: int) -> float:
        """Seconds to load `[a, b)` back from the lower tier, per group."""
        if b <= a:
            return 0.0
        if self.total is not None:
            return self.total.reload_seconds(a, b)
        return sum(self.for_group(group_id).reload_seconds(a, b) for group_id in groups)

    def over(self, groups: Iterable[int]) -> PrefillCostModel:
        """This collection as one model, for a span that covers exactly
        `groups`. The group polynomials are in the same variable, so their sum
        is a polynomial of the same degree -- what a caller that prices a span
        as a whole (a restore's wait, a segment's gain) needs without changing
        its arithmetic."""
        if self.total is not None:
            return self.total
        summed = [0.0] * (MAX_DEGREE + 1)
        for group_id in groups:
            model = self.for_group(group_id)
            for degree in range(len(model.coefficients)):
                summed[degree] += model.coefficients[degree]
        while len(summed) > 1 and summed[-1] == 0.0:
            summed.pop()
        return PrefillCostModel(tuple(summed), self.reload_per_token)


def costs_from_polynomial(
    polynomial: Mapping[str, Sequence[float]] | None,
    coefficients: Sequence[float] | None = None,
) -> PrefillCosts | None:
    """The prefill costs a configuration asks for.

    `polynomial` is the per-group form: a map of group index (as a string) to
    `c0, c1[, c2]` seconds per token, plus `"default"` for the groups it does
    not name. `coefficients` is the whole-span `(d, e)` or `(d, e, r)` pair
    this shipped as first, and is what an unnamed configuration means. Neither
    set is no cost model at all (GDS eviction has nothing to rank by, and the
    configuration says so).
    """
    if polynomial is not None:
        if coefficients is not None:
            raise ValueError(
                "give prefill costs either per group or as one pair, not both: "
                f"prefill_cost_polynomial={polynomial}, "
                f"prefill_cost_coefficients={coefficients}"
            )
        if "default" not in polynomial:
            raise ValueError(
                "prefill_cost_polynomial needs a 'default' entry for the groups "
                f"it does not name, got {sorted(polynomial)}"
            )
        by_group: dict[int, PrefillCostModel] = {}
        for key, value in polynomial.items():
            if key == "default":
                continue
            try:
                group_id = int(key)
            except (TypeError, ValueError):
                raise ValueError(
                    f"prefill_cost_polynomial keys are 'default' or a group "
                    f"index, got {key!r}"
                ) from None
            by_group[group_id] = PrefillCostModel(tuple(float(c) for c in value))
        return PrefillCosts(
            by_group=by_group,
            default=PrefillCostModel(tuple(float(c) for c in polynomial["default"])),
        )
    if coefficients is not None:
        if len(coefficients) not in (2, 3):
            raise ValueError(
                "prefill_cost_coefficients are (d, e) or (d, e, r), "
                f"got {coefficients}"
            )
        return PrefillCosts(
            total=PrefillCostModel.from_pair(
                float(coefficients[0]),
                float(coefficients[1]),
                float(coefficients[2]) if len(coefficients) == 3 else None,
            )
        )
    return None
