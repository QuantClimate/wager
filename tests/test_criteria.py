"""Tests for xarray-native Criterion protocol, from_callable, and built-in criteria."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from pydantic import ValidationError

from wager import (
    CARA,
    CashInvariantCriterion,
    Criterion,
    CVaR,
    DifferentiableCriterion,
    ExpectedValue,
    MeanCVaR,
    ThresholdProbability,
    from_callable,
)
from wager.criteria import LossFramedCriterion


def _da(values: np.ndarray, actions: list[str] | None = None) -> xr.DataArray:
    if values.ndim == 1:
        return xr.DataArray(values, dims=("sample",))
    coords = {"action": actions} if actions is not None else {}
    return xr.DataArray(values, dims=("sample", "action"), coords=coords)


def test_protocol_and_from_callable() -> None:
    criteria = (
        ExpectedValue(),
        CVaR(alpha=0.05),
        MeanCVaR(alpha=0.05, risk_weight=0.5),
        CARA(risk_aversion=0.1),
        ThresholdProbability(threshold=5.0),
    )
    for crit in criteria:
        assert isinstance(crit, Criterion)
        assert isinstance(crit, DifferentiableCriterion)

    cash_invariant = (
        ExpectedValue(),
        CVaR(alpha=0.05),
        MeanCVaR(alpha=0.05, risk_weight=0.5),
        CARA(risk_aversion=0.1),
    )
    for crit in cash_invariant:
        assert isinstance(crit, CashInvariantCriterion)
        assert crit.is_cash_invariant is True

    assert not isinstance(ThresholdProbability(threshold=5.0), CashInvariantCriterion)

    p10 = from_callable(lambda p: p.quantile(0.10, dim="sample"), name="p10")
    assert isinstance(p10, Criterion)
    assert not isinstance(p10, DifferentiableCriterion)
    assert not isinstance(p10, CashInvariantCriterion)
    assert p10.name == "p10"

    payoffs = _da(np.column_stack([np.arange(11.0), np.full(11, 5.0)]), ["a", "b"])
    scores = p10.score(payoffs)
    assert scores.dims == ("action",)
    np.testing.assert_allclose(scores.values, [1.0, 5.0])

    for crit in criteria:
        psi = crit.influence(payoffs)
        assert psi.dims == ("sample", "action")
        assert list(psi.coords["action"].values) == ["a", "b"]
        np.testing.assert_allclose(psi.mean(dim="sample").values, 0.0, atol=1e-12)


def test_cvar_and_mean_cvar_properties() -> None:
    rng = np.random.default_rng(0)
    payoffs = _da(rng.normal(size=(500, 3)), ["a", "b", "c"])

    ev = ExpectedValue().score(payoffs)
    cvar_1 = CVaR(alpha=1.0).score(payoffs)
    np.testing.assert_allclose(cvar_1.values, ev.values)
    assert list(ev.coords["action"].values) == ["a", "b", "c"]

    cvar_05 = CVaR(alpha=0.05).score(payoffs)
    blend = MeanCVaR(alpha=0.05, risk_weight=0.4).score(payoffs)
    np.testing.assert_allclose(blend.values, 0.6 * ev.values + 0.4 * cvar_05.values)

    # Exact fractional cutoff on [0, 1, 2, 3, 4] with alpha=0.3 -> (0 + 0.5*1)/1.5
    small = _da(np.array([4.0, 0.0, 3.0, 1.0, 2.0]))
    assert small.dims == ("sample",)
    scalar_score = CVaR(alpha=0.3).score(small)
    assert scalar_score.dims == ()
    assert np.isclose(float(scalar_score), 1.0 / 3.0)


def test_cara_certainty_equivalent_and_stability() -> None:
    rng = np.random.default_rng(42)
    # Normal(mu=10, sigma=2): exact CE = mu - 0.5 * gamma * sigma^2 = 9.6
    draws = rng.normal(loc=10.0, scale=2.0, size=20_000)
    payoffs = _da(draws)

    ce = float(CARA(risk_aversion=0.2).score(payoffs))
    assert abs(ce - 9.6) < 0.05

    ce_tol = float(CARA.from_risk_tolerance(tolerance=5.0).score(payoffs))
    assert np.isclose(ce, ce_tol)

    assert np.isclose(
        float(CARA(risk_aversion=0.0).score(payoffs)),
        float(ExpectedValue().score(payoffs)),
    )

    # Numerically stable on large magnitudes (no exp overflow)
    large = _da(np.array([1e6, 1e6 + 10.0]))
    score = float(CARA(risk_aversion=1.0).score(large))
    assert np.isfinite(score)
    assert 1e6 <= score <= 1e6 + 10.0


def test_shape_invariance_1d_and_2d() -> None:
    arr_1d = _da(np.array([1.0, 2.0, 3.0, 4.0]))
    criteria = (
        ExpectedValue(),
        CVaR(alpha=0.5),
        MeanCVaR(alpha=0.5, risk_weight=0.5),
        CARA(risk_aversion=0.1),
        ThresholdProbability(threshold=2.5),
    )
    for crit in criteria:
        assert crit.score(arr_1d).dims == ()


def test_pydantic_and_input_validation_errors() -> None:
    with pytest.raises(ValidationError):
        CVaR(alpha=0.0)
    with pytest.raises(ValidationError):
        CVaR(alpha=float("nan"))
    with pytest.raises(ValidationError):
        MeanCVaR(risk_weight=1.5)
    with pytest.raises(ValidationError):
        CARA(risk_aversion=-0.1)
    with pytest.raises(ValidationError):
        CVaR(unknown_arg=0.1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ThresholdProbability(threshold=float("nan"))
    with pytest.raises(ValidationError):
        ThresholdProbability(threshold=float("inf"))
    with pytest.raises(ValidationError):
        ThresholdProbability(unknown_arg=1.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ThresholdProbability(1.0)  # ty: ignore[too-many-positional-arguments]
    with pytest.raises(ValidationError):
        ThresholdProbability().threshold = 2.0
    with pytest.raises(ValueError, match="tolerance"):
        CARA.from_risk_tolerance(tolerance=0.0)
    with pytest.raises(ValueError, match="sample"):
        ExpectedValue().score(xr.DataArray([1.0, 2.0], dims=("other",)))
    with pytest.raises(ValueError, match="non-finite"):
        ExpectedValue().score(_da(np.array([1.0, np.nan])))
    with pytest.raises(TypeError, match="callable"):
        from_callable(123)  # ty: ignore[invalid-argument-type]


def test_threshold_probability_exact_influence_and_loss_protocol() -> None:
    default_tp = ThresholdProbability()
    assert default_tp.threshold == 0.0
    assert default_tp.name == "threshold_prob(0)"
    assert isinstance(default_tp, LossFramedCriterion)
    assert not isinstance(ExpectedValue(), LossFramedCriterion)
    assert default_tp.canonical_for_loss().threshold == 0.0

    tp = ThresholdProbability(threshold=2.0)
    assert tp.name == "threshold_prob(2)"
    assert tp.canonical_for_loss() == ThresholdProbability(threshold=-2.0)

    # Exact boundary inclusivity: payoff == threshold counts as attained
    payoffs = _da(
        np.column_stack(
            [
                np.array([0.0, 1.0, 2.0, 3.0]),  # 2/4 >= 2.0
                np.array([2.0, 2.0, 2.0, 2.0]),  # 4/4 >= 2.0
                np.array([-1.0, 0.0, 1.0, 1.99]),  # 0/4 >= 2.0
            ]
        ),
        ["half", "all", "none"],
    )
    scores = tp.score(payoffs)
    np.testing.assert_allclose(scores.values, [0.5, 1.0, 0.0])

    psi = tp.influence(payoffs)
    assert psi.dims == ("sample", "action")
    expected_psi = np.column_stack(
        [
            np.array([-0.5, -0.5, 0.5, 0.5]),
            np.zeros(4),
            np.zeros(4),
        ]
    )
    np.testing.assert_allclose(psi.values, expected_psi)
    np.testing.assert_allclose(tp.to_loss_score(scores).values, [0.5, 0.0, 1.0])
