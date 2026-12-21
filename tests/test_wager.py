"""Tests for Decision composition, native loss framing, table results, and EVPI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

import wager
from wager import (
    CARA,
    Belief,
    CVaR,
    Decision,
    ExpectedValue,
    MeanCVaR,
    from_callable,
)


def test_payoff_mode_table_and_cvar_shift() -> None:
    safe = np.full(100, 5.0)
    risky = np.concatenate([np.full(10, -30.0), np.full(90, 10.0)])

    problem = Decision.from_payoffs({"safe": safe, "risky": risky})

    ev = problem.solve()
    assert ev.sense == "maximise"
    assert ev.best_action == "risky"
    assert np.isclose(ev.best_score, 6.0)
    assert np.isclose(float(ev.table["prob_best"].sel(action="risky")), 0.9)
    assert np.isclose(float(ev.table["expected"].sel(action="safe")), 5.0)
    assert "DecisionResult" in str(ev)

    cvar = problem.solve(CVaR(alpha=0.10))
    assert cvar.best_action == "safe"
    assert np.isclose(float(cvar.table["score"].sel(action="safe")), 5.0)
    assert np.isclose(float(cvar.table["score"].sel(action="risky")), -30.0)


def test_native_positive_loss_framing() -> None:
    # Risky action: costs 2 in 90% of draws, 50 in worst 10% -> EV=6.8, CVaR_0.1=50
    # Steady action: always costs 10 -> EV=10, CVaR_0.1=10
    steady = np.full(100, 10.0)
    tail_heavy = np.concatenate([np.full(90, 2.0), np.full(10, 50.0)])

    problem = Decision.from_losses({"steady": steady, "tail_heavy": tail_heavy})
    assert problem.sense == "minimise"

    ev = problem.solve(ExpectedValue())
    assert ev.best_action == "tail_heavy"
    assert np.isclose(ev.best_score, 6.8)
    assert np.isclose(float(ev.table["expected"].sel(action="steady")), 10.0)
    assert float(ev.table["expected_regret"].sel(action="steady")) > 0.0

    cvar = problem.solve(CVaR(alpha=0.10))
    assert cvar.best_action == "steady"
    assert np.isclose(cvar.best_score, 10.0)
    assert np.isclose(float(cvar.table["score"].sel(action="tail_heavy")), 50.0)

    cara = problem.solve(CARA(risk_aversion=0.1))
    assert float(cara.table["score"].sel(action="tail_heavy")) > 6.8


def test_multidim_datatree_loss_and_scalar_broadcast() -> None:
    rng = np.random.default_rng(7)
    ds = xr.Dataset(
        {
            "fuel": xr.DataArray(
                rng.normal(loc=100.0, scale=15.0, size=(2, 50, 3)),
                dims=("chain", "draw", "horizon"),
                coords={"horizon": [1, 2, 3]},
            )
        }
    )
    dt = xr.DataTree.from_dict({"posterior_predictive": ds})

    def cost(hedge: float, draws: xr.Dataset):
        if hedge == 1.0:
            return 300.0
        blended = (1.0 - hedge) * draws["fuel"] + hedge * 100.0
        return blended.sum(dim="horizon")

    problem = Decision(
        Belief.from_datatree(dt, group="posterior_predictive"),
        actions=[0.0, 0.5, 1.0],
        loss=cost,
    )
    assert problem.n_chains == 2
    assert problem.n_samples == 100
    assert problem.outcomes.dims == ("chain", "draw", "action")

    cmp = problem.compare(
        [ExpectedValue(), MeanCVaR(alpha=0.10, risk_weight=0.5), CVaR(alpha=0.10)]
    )
    assert dict(cmp.table.sizes) == {"criterion": 3, "action": 3}
    assert "ComparisonResult" in str(cmp)


def test_evpi_payoff_and_loss_modes() -> None:
    p_payoff = Decision.from_payoffs(
        {"A": [10.0, 0.0, 10.0, 0.0], "B": [0.0, 10.0, 0.0, 10.0]}
    )
    r1 = p_payoff.evpi()
    assert np.isclose(r1.value, 5.0)
    assert np.isclose(r1.expected_current, 5.0)
    assert np.isclose(r1.expected_perfect_info, 10.0)

    p_loss = Decision.from_losses(
        {"A": [0.0, 10.0, 0.0, 10.0], "B": [10.0, 0.0, 10.0, 0.0]}
    )
    r2 = p_loss.evpi()
    assert np.isclose(r2.value, 5.0)
    assert np.isclose(r2.expected_current, 5.0)
    assert np.isclose(r2.expected_perfect_info, 0.0)
    assert "EVPI" in str(r2)


def test_from_callable_and_validation_errors() -> None:
    problem = Decision.from_payoffs({"a": [1.0, 100.0], "b": [5.0, 6.0]})
    res = problem.solve(from_callable(lambda p: p.min(dim="sample"), name="min"))
    assert res.best_action == "b"

    with pytest.raises(ValidationError):
        problem.solve(lambda p: p.mean(dim="sample"))  # ty: ignore[invalid-argument-type]

    ds = xr.Dataset({"x": (("sample", "horizon"), np.ones((4, 3)))})
    with pytest.raises(ValueError, match="unreduced dim"):
        Decision(Belief.from_dataset(ds), actions=["a"], payoff=lambda _a, d: d["x"])

    with pytest.raises(ValidationError):
        Decision(ds, actions=["a"], payoff=lambda _a, d: d["x"])  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="Duplicate"):
        Decision(
            Belief.from_mapping({"x": [1.0, 2.0]}),
            actions=["a", "a"],
            payoff=lambda _a, d: d["x"],
        )
    with pytest.raises(ValueError, match="non-finite"):
        Decision.from_payoffs({"a": [1.0, np.nan]})

    da = xr.DataArray(
        np.array([[1.0, 5.0], [2.0, 4.0]]),
        dims=("sample", "strategy"),
        coords={"strategy": ["low", "high"]},
    )
    assert Decision.from_payoffs(da).solve().best_action == "high"

    df = pd.DataFrame({"cheap": [1.0, 2.0], "expensive": [10.0, 12.0]})
    assert Decision.from_dataframe(df, sense="minimise").solve().best_action == "cheap"
    assert Decision.from_dataframe(df).solve().best_action == "expensive"
    with pytest.raises(ValidationError):
        Decision.from_losses(df)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="to_dataarray"):
        Decision.from_payoffs(xr.Dataset({"a": (("sample",), [1.0, 2.0])}))


def test_version_exposed() -> None:
    assert wager.__version__ == "0.0.1"
