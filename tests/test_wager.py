"""Tests for Decision composition, native loss framing, table results, and EVPI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError
from scipy.stats import norm

import wager
from wager import (
    CARA,
    Belief,
    Constraint,
    CVaR,
    Decision,
    EVPIResult,
    EVPPIResult,
    EVSIResult,
    ExpectedValue,
    MeanCVaR,
    ThresholdProbability,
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
    assert r1.criterion == "expected_value"
    assert np.isclose(r1.value, 5.0)
    assert np.isclose(r1.current_score, 5.0)
    assert np.isclose(r1.perfect_info_score, 10.0)

    p_loss = Decision.from_losses(
        {"A": [0.0, 10.0, 0.0, 10.0], "B": [10.0, 0.0, 10.0, 0.0]}
    )
    r2 = p_loss.evpi()
    assert r2.criterion == "expected_value"
    assert np.isclose(r2.value, 5.0)
    assert np.isclose(r2.current_score, 5.0)
    assert np.isclose(r2.perfect_info_score, 0.0)
    assert "EVPI" in str(r2)


def test_risk_aware_evpi_buying_price_and_guardrails() -> None:
    rng = np.random.default_rng(42)
    z = rng.normal(loc=0.0, scale=10.0, size=1000)
    payoff_prob = Decision.from_payoffs({"safe": np.zeros_like(z), "pos": z, "neg": -z})
    loss_prob = Decision.from_losses(
        {"safe": np.full_like(z, 10.0), "pos": 10.0 - z, "neg": 10.0 + z}
    )

    criteria = (
        ExpectedValue(),
        CVaR(alpha=0.10),
        MeanCVaR(alpha=0.10, risk_weight=0.5),
        CARA(risk_aversion=0.05),
    )
    max_payoff = payoff_prob.payoffs.max(dim="action")
    for crit in criteria:
        res_p = payoff_prob.evpi(crit)
        assert res_p.criterion == crit.name
        assert res_p.sense == "maximise"
        assert res_p.value > 0.0
        assert res_p.perfect_info_score > res_p.current_score
        assert np.isclose(res_p.perfect_info_score - res_p.current_score, res_p.value)
        # Cash-invariance buying-price identity: rho(max_a Y_a - v) == rho(Y_a*)
        net_perfect = float(crit.score(max_payoff - res_p.value))
        assert np.isclose(net_perfect, res_p.current_score, atol=1e-12)

        res_l = loss_prob.evpi(crit)
        assert res_l.criterion == crit.name
        assert res_l.sense == "minimise"
        assert res_l.value > 0.0
        assert res_l.perfect_info_score < res_l.current_score
        assert np.isclose(res_l.current_score - res_l.perfect_info_score, res_l.value)
        # Same shift up to constant offset => identical EVPI value
        assert np.isclose(res_l.value, res_p.value, atol=1e-12)

    # CARA(0) reduces smoothly to ExpectedValue EVPI
    assert np.isclose(
        payoff_prob.evpi(CARA(risk_aversion=0.0)).value,
        payoff_prob.evpi(ExpectedValue()).value,
    )

    # Strictly dominant action has zero EVPI and zero MCSE
    dom = Decision.from_payoffs(
        {"best": np.full(50, 10.0), "worst": np.full(50, 2.0)}
    ).evpi(CVaR(alpha=0.10))
    assert dom.value == 0.0
    assert dom.mc_se == 0.0
    assert np.isclose(dom.current_score, dom.perfect_info_score)

    # Non-cash-invariant criteria are rejected explicitly
    with pytest.raises(TypeError, match="not cash-invariant"):
        payoff_prob.evpi(ThresholdProbability(threshold=0.0))
    with pytest.raises(TypeError, match="not cash-invariant"):
        payoff_prob.evpi(from_callable(lambda p: p.median(dim="sample"), name="med"))

    class _FalseCashInvariant:
        @property
        def name(self) -> str:
            return "false_ci"

        @property
        def is_cash_invariant(self) -> bool:
            return False

        def score(self, payoffs: xr.DataArray) -> xr.DataArray:
            return payoffs.mean(dim="sample")

    with pytest.raises(TypeError, match="not cash-invariant"):
        payoff_prob.evpi(_FalseCashInvariant())

    # Invalid non-Criterion input fails at boundary validation
    with pytest.raises(ValidationError):
        payoff_prob.evpi("not_a_criterion")  # ty: ignore[invalid-argument-type]

    # EVPIResult validates ess (> 0 finite or NaN)
    with pytest.raises(ValidationError, match="ess"):
        EVPIResult(
            sense="maximise",
            value=1.0,
            mc_se=0.1,
            ess=0.0,
            current_score=5.0,
            perfect_info_score=6.0,
        )
    with pytest.raises(ValidationError, match="ess"):
        EVPIResult(
            sense="maximise",
            value=1.0,
            mc_se=0.1,
            ess=float("inf"),
            current_score=5.0,
            perfect_info_score=6.0,
        )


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
    assert wager.__version__ == "0.0.2"


def test_threshold_probability_payoff_and_loss_framing() -> None:
    # Payoff mode: P(Y >= 5.0)
    payoff_prob = Decision.from_payoffs(
        {
            "steady": np.array([5.0, 5.0, 5.0, 5.0]),  # P(Y >= 5) = 1.0
            "volatile": np.array([0.0, 4.9, 5.0, 20.0]),  # P(Y >= 5) = 0.5
        }
    )
    res_p = payoff_prob.solve(ThresholdProbability(threshold=5.0))
    assert res_p.sense == "maximise"
    assert res_p.criterion == "threshold_prob(5)"
    assert res_p.best_action == "steady"
    assert np.isclose(res_p.best_score, 1.0)
    assert np.isclose(float(res_p.table["score"].sel(action="volatile")), 0.5)
    assert np.isclose(float(res_p.table["diff"].sel(action="volatile")), -0.5)
    assert "feasible" not in res_p.table

    # Loss mode: P(loss > 100.0) in [0, 1], lower is better, equality is non-breach
    loss_prob = Decision.from_losses(
        {
            "buffered": np.array([80.0, 90.0, 100.0, 120.0]),  # P(L > 100) = 0.25
            "exposed": np.array([50.0, 101.0, 150.0, 200.0]),  # P(L > 100) = 0.75
        }
    )
    res_l = loss_prob.solve(ThresholdProbability(threshold=100.0))
    assert res_l.sense == "minimise"
    assert res_l.criterion == "threshold_prob(100)"
    assert res_l.best_action == "buffered"
    assert np.isclose(res_l.best_score, 0.25)
    assert np.isclose(float(res_l.table["score"].sel(action="exposed")), 0.75)
    assert np.isclose(float(res_l.table["diff"].sel(action="exposed")), 0.5)
    assert np.isclose(float(res_l.table["diff"].sel(action="buffered")), 0.0)
    assert float(res_l.table["diff_se"].sel(action="buffered")) == 0.0

    # Zero threshold under loss framing
    res_zero = Decision.from_losses(
        {"a": np.array([-1.0, 0.0, 0.0, 1.0]), "b": np.array([1.0, 2.0, 3.0, 4.0])}
    ).solve(ThresholdProbability())
    assert res_zero.best_action == "a"
    assert np.isclose(res_zero.best_score, 0.25)
    assert np.isclose(float(res_zero.table["score"].sel(action="b")), 1.0)

    # Works cleanly inside compare() on loss framing
    cmp = loss_prob.compare([ExpectedValue(), ThresholdProbability(threshold=100.0)])
    assert cmp.winners["threshold_prob(100)"] == "buffered"
    assert "feasible" not in cmp.table


def test_constraint_validation_and_names() -> None:
    c_low = Constraint(CVaR(alpha=0.05), lower=-100.0)
    assert c_low.name == "cvar(0.05) >= -100"

    c_high = Constraint(criterion=ThresholdProbability(threshold=100.0), upper=0.05)
    assert c_high.name == "threshold_prob(100) <= 0.05"

    c_both = Constraint(ExpectedValue(), lower=0.0, upper=10.0)
    assert c_both.name == "0 <= expected_value <= 10"

    c_eq = Constraint(ExpectedValue(), lower=5.0, upper=5.0)
    assert c_eq.lower == 5.0
    assert c_eq.upper == 5.0

    with pytest.raises(ValidationError, match="lower"):
        Constraint(CVaR(alpha=0.05))
    with pytest.raises(ValidationError, match="exceeds"):
        Constraint(CVaR(alpha=0.05), lower=10.0, upper=5.0)
    with pytest.raises(ValidationError):
        Constraint(CVaR(alpha=0.05), lower=float("nan"))
    with pytest.raises(ValidationError):
        Constraint(CVaR(alpha=0.05), upper=float("inf"))
    with pytest.raises(ValidationError):
        Constraint("not_a_criterion", lower=0.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        Constraint(CVaR(alpha=0.05), -100.0)  # ty: ignore[too-many-positional-arguments]
    with pytest.raises(ValidationError):
        c_low.lower = 0.0


def test_constrained_solve_and_compare_payoffs_and_losses() -> None:
    # Payoff framing: risky has highest EV (6.0) but CVaR(0.10) = -30.0
    safe = np.full(100, 5.0)
    moderate = np.concatenate([np.full(10, -5.0), np.full(90, 7.0)])  # EV=5.8, CVaR=-5
    risky = np.concatenate([np.full(10, -30.0), np.full(90, 10.0)])  # EV=6.0, CVaR=-30
    payoff_problem = Decision.from_payoffs(
        {"safe": safe, "moderate": moderate, "risky": risky}
    )

    # Exact boundary equality (lower=-5.0) keeps moderate feasible
    res = payoff_problem.solve(
        ExpectedValue(), constraints=[Constraint(CVaR(alpha=0.10), lower=-5.0)]
    )
    assert res.best_action == "moderate"
    assert np.isclose(res.best_score, 5.8)
    assert list(res.table["feasible"].values) == [True, True, False]
    assert np.isclose(float(res.table["diff"].sel(action="moderate")), 0.0)
    assert np.isclose(float(res.table["diff"].sel(action="risky")), 0.2)
    assert float(res.table["diff_se"].sel(action="moderate")) == 0.0
    assert float(res.table["diff_se"].sel(action="risky")) > 0.0

    # Two-sided bound filters both extremes
    res_band = payoff_problem.solve(
        ExpectedValue(),
        constraints=[Constraint(ExpectedValue(), lower=5.5, upper=5.9)],
    )
    assert res_band.best_action == "moderate"
    assert list(res_band.table["feasible"].values) == [False, True, False]

    # Loss framing with CVaR + ThresholdProbability breach cap
    # cheap_risky: E[L]=6.8, CVaR_0.1=50, P(L > 20)=0.10
    # balanced:    E[L]=8.5, CVaR_0.1=15, P(L > 20)=0.00
    # pricey_safe: E[L]=12.0, CVaR_0.1=12, P(L > 20)=0.00
    cheap_risky = np.concatenate([np.full(90, 2.0), np.full(10, 50.0)])
    balanced = np.concatenate([np.full(90, 7.777777777777778), np.full(10, 15.0)])
    pricey_safe = np.full(100, 12.0)
    loss_problem = Decision.from_losses(
        {
            "cheap_risky": cheap_risky,
            "balanced": balanced,
            "pricey_safe": pricey_safe,
        }
    )

    loss_constraints = [
        Constraint(CVaR(alpha=0.10), upper=20.0),
        Constraint(ThresholdProbability(threshold=20.0), upper=0.05),
    ]
    res_loss = loss_problem.solve(ExpectedValue(), constraints=loss_constraints)
    assert res_loss.best_action == "balanced"
    assert list(res_loss.table["feasible"].values) == [False, True, True]

    # compare() threads constraints to all criteria
    cmp = loss_problem.compare(
        [ExpectedValue(), CVaR(alpha=0.10)], constraints=loss_constraints
    )
    assert cmp.winners["expected_value"] == "balanced"
    assert cmp.winners["cvar(0.1)"] == "pricey_safe"
    assert "feasible" in cmp.table
    assert list(cmp.table["feasible"].sel(criterion="expected_value").values) == [
        False,
        True,
        True,
    ]

    # Single infeasible constraint alongside a non-binding one lists only violated
    with pytest.raises(
        ValueError, match=r"No feasible action.*cvar\(0\.1\) <= 5"
    ) as ei:
        loss_problem.solve(
            ExpectedValue(),
            constraints=[
                Constraint(ExpectedValue(), upper=100.0),
                Constraint(CVaR(alpha=0.10), upper=5.0),
            ],
        )
    assert "expected_value <= 100" not in str(ei.value)

    # Jointly infeasible constraints list all constraints that eliminated actions
    with pytest.raises(
        ValueError,
        match=r"No feasible action.*expected_value <= 7.*threshold_prob\(20\) <= 0\.05",
    ):
        loss_problem.compare(
            [ExpectedValue()],
            constraints=[
                Constraint(ExpectedValue(), upper=7.0),
                Constraint(ThresholdProbability(threshold=20.0), upper=0.05),
            ],
        )

    # Boundary validation rejects invalid constraint items
    with pytest.raises(ValidationError):
        loss_problem.solve(constraints=["invalid"])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValidationError):
        loss_problem.compare(constraints=["invalid"])  # ty: ignore[invalid-argument-type]


def test_evppi_single_multi_param_multidim_and_loss_framing() -> None:
    rng = np.random.default_rng(77)
    n_samples = 4000
    mu1, sd1 = 0.3, 2.0
    sd2 = 1.5
    belief = Belief.from_mapping(
        {
            "theta_1": rng.normal(mu1, sd1, size=n_samples),
            "theta_2": rng.normal(0.0, sd2, size=n_samples),
            "noise": rng.normal(0.0, 1.0, size=n_samples),
        }
    )
    dec = Decision(
        belief,
        actions=["status_quo", "act"],
        payoff=lambda a, d: 0.0 if a == "status_quo" else d["theta_1"] + d["theta_2"],
    )

    # Single-parameter EVPPI matches exact closed-form Normal-Normal oracle
    r1 = dec.evppi("theta_1")
    z = mu1 / sd1
    exact_theta1 = mu1 * float(norm.cdf(z)) + sd1 * float(norm.pdf(z)) - max(mu1, 0.0)
    assert r1.params == ("theta_1",)
    assert r1.n_features == 1
    assert r1.sense == "maximise"
    assert abs(r1.value - exact_theta1) < max(3.0 * r1.mc_se, 0.05)
    assert np.isclose(r1.partial_info_score - r1.current_score, r1.value)

    # Full parameter subset approaches exact EVPI
    r_all = dec.evppi(["theta_1", "theta_2"])
    evpi_res = dec.evpi()
    assert r_all.params == ("theta_1", "theta_2")
    assert r_all.n_features == 2
    assert abs(r_all.value - evpi_res.value) < max(3.0 * r_all.mc_se, 0.05)

    # Pure-noise parameter yields unbiased near-zero EVPPI
    r_noise = dec.evppi("noise")
    assert abs(r_noise.value) < 3.0 * max(r_noise.mc_se, 1e-3)

    # Trailing domain coords flattened cleanly on MCMC belief (chain-split folds)
    demand = xr.DataArray(
        rng.normal(0.0, 2.0, size=(4, 250, 2)),
        dims=("chain", "draw", "store"),
        coords={"store": ["north", "south"]},
    )
    mcmc_belief = Belief.from_dataset(xr.Dataset({"demand": demand}))
    mcmc_dec = Decision(
        mcmc_belief,
        actions=["hold", "expand"],
        loss=lambda a, d: 10.0 if a == "hold" else 10.0 - d["demand"].sum(dim="store"),
    )
    r_mcmc = mcmc_dec.evppi("demand")
    assert r_mcmc.sense == "minimise"
    assert r_mcmc.n_features == 2
    assert r_mcmc.n_folds == 4
    assert r_mcmc.partial_info_score < r_mcmc.current_score
    assert np.isclose(r_mcmc.current_score - r_mcmc.partial_info_score, r_mcmc.value)
    assert abs(r_mcmc.value - mcmc_dec.evpi().value) < max(3.0 * r_mcmc.mc_se, 0.08)

    # Precomputed Decision.from_losses(..., belief=belief) also supports evppi()
    pre = Decision.from_losses(mcmc_dec.outcomes, belief=mcmc_belief)
    assert np.isclose(pre.evppi("demand").value, r_mcmc.value, atol=1e-12)


def test_evppi_validation_errors() -> None:
    no_belief = Decision.from_payoffs({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0] * 4})
    with pytest.raises(ValueError, match="requires a Belief"):
        no_belief.evppi("x")

    belief = Belief.from_mapping(
        {"x": [1.0, 2.0, 3.0, 4.0], "bad": [1.0, np.nan, 3.0, 4.0]}
    )
    dec = Decision(
        belief, actions=["a", "b"], payoff=lambda a, d: d["x"] if a == "a" else 0.0
    )

    with pytest.raises(ValueError, match="at least one parameter"):
        dec.evppi([])
    with pytest.raises(ValueError, match="Duplicate"):
        dec.evppi(["x", "x"])
    with pytest.raises(KeyError, match="not found"):
        dec.evppi("missing")
    with pytest.raises(ValueError, match="non-finite"):
        dec.evppi("bad")
    with pytest.raises(ValidationError):
        dec.evppi("x", smoother="not_a_smoother")  # ty: ignore[invalid-argument-type]

    r2 = xr.DataArray([0.5], dims=("action",), coords={"action": ["a"]})
    with pytest.raises(ValidationError, match="ess"):
        EVPPIResult(
            params=("x",),
            sense="maximise",
            smoother="penalised_spline(k=10)",
            value=1.0,
            mc_se=0.1,
            ess=-5.0,
            current_score=2.0,
            partial_info_score=3.0,
            r_squared=r2,
            n_folds=5,
            n_features=1,
        )


def test_evsi_closed_form_oracle_enbs_and_input_paths() -> None:
    rng = np.random.default_rng(88)
    n_samples = 4000
    mu1, sd1 = 0.2, 2.0
    sd2 = 1.5
    sigma_obs = 4.0

    belief = Belief.from_mapping(
        {
            "theta_1": rng.normal(mu1, sd1, size=n_samples),
            "theta_2": rng.normal(0.0, sd2, size=n_samples),
        }
    )
    dec = Decision(
        belief,
        actions=["status_quo", "act"],
        payoff=lambda a, d: 0.0 if a == "status_quo" else d["theta_1"] + d["theta_2"],
    )

    def _exact_evsi(n_obs: int) -> float:
        post_mean_sd = sd1**2 / np.sqrt(sd1**2 + sigma_obs**2 / n_obs)
        z = mu1 / post_mean_sd
        return (
            mu1 * float(norm.cdf(z)) + post_mean_sd * float(norm.pdf(z)) - max(mu1, 0.0)
        )

    def _sim(n_obs: int):
        def _fn(ds: xr.Dataset, gen: np.random.Generator) -> np.ndarray:
            theta = ds["theta_1"].values
            return gen.normal(theta, sigma_obs / np.sqrt(n_obs))

        return _fn

    # EVSI increases monotonically with sample size and matches Normal-Normal oracle
    r_small = dec.evsi(simulate=_sim(4), seed=1, cost=0.10)
    r_large = dec.evsi(simulate=_sim(64), seed=1, cost=1.00)
    assert abs(r_small.value - _exact_evsi(4)) < max(3.0 * r_small.mc_se, 0.05)
    assert abs(r_large.value - _exact_evsi(64)) < max(3.0 * r_large.mc_se, 0.05)
    assert r_large.value > r_small.value
    assert r_small.cost == 0.10
    assert r_small.net_benefit is not None
    assert np.isclose(r_small.net_benefit, r_small.value - 0.10)
    assert r_small.net_benefit > 0.0
    assert r_large.net_benefit is not None
    assert r_large.net_benefit < 0.0

    # Deterministic seed reproducibility
    assert np.isclose(
        dec.evsi(simulate=_sim(4), seed=1).value,
        r_small.value,
        atol=1e-12,
    )

    # Pure-noise study produces unbiased near-zero EVSI
    r_noise = dec.evsi(
        simulate=lambda ds, gen: gen.normal(0.0, 1.0, size=ds["theta_1"].shape),
        seed=2,
    )
    assert abs(r_noise.value) < 3.0 * max(r_noise.mc_se, 1e-3)
    assert r_noise.cost is None
    assert r_noise.net_benefit is None

    # Pre-simulated Dataset & DataArray on MCMC loss-framed Decision (no Belief needed)
    t_mcmc = rng.normal(0.0, 2.0, size=(4, 250))
    y_bar = rng.normal(t_mcmc, 1.0)
    y_bar_2 = rng.normal(t_mcmc, 1.0)
    loss_dec = Decision.from_losses(
        {"keep": np.full_like(t_mcmc, 10.0), "switch": 10.0 - t_mcmc}
    )
    ds_study = xr.Dataset(
        {
            "s1": (("chain", "draw"), y_bar),
            "s2": (("chain", "draw"), y_bar_2),
        }
    )
    r_ds = loss_dec.evsi(data=ds_study, cost=0.05)
    assert r_ds.sense == "minimise"
    assert r_ds.n_features == 2
    assert r_ds.n_folds == 4
    assert r_ds.value > 0.4
    assert r_ds.sample_info_score < r_ds.current_score
    assert np.isclose(r_ds.current_score - r_ds.sample_info_score, r_ds.value)
    assert r_ds.net_benefit is not None
    assert np.isclose(r_ds.net_benefit, r_ds.value - 0.05)

    # DataArray and flat ndarray on MCMC Decision both work
    r_da = loss_dec.evsi(data=ds_study["s1"])
    r_arr = loss_dec.evsi(data=y_bar.ravel())
    assert np.isclose(r_da.value, r_arr.value, atol=1e-12)


def test_evsi_validation_errors() -> None:
    belief = Belief.from_mapping({"x": [1.0, 2.0, 3.0, 4.0]})
    dec = Decision(
        belief, actions=["a", "b"], payoff=lambda a, d: d["x"] if a == "a" else 0.0
    )
    no_belief = Decision.from_payoffs({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.0] * 4})

    with pytest.raises(ValueError, match="exactly one of `data` or `simulate`"):
        dec.evsi()
    with pytest.raises(ValueError, match="exactly one of `data` or `simulate`"):
        dec.evsi(
            data=np.array([1.0, 2.0, 3.0, 4.0]),
            simulate=lambda ds, _rng: ds["x"],
        )
    with pytest.raises(ValueError, match="`seed` is only supported"):
        dec.evsi(data=np.array([1.0, 2.0, 3.0, 4.0]), seed=0)
    with pytest.raises(ValueError, match="cost must be finite and >= 0"):
        dec.evsi(data=np.array([1.0, 2.0, 3.0, 4.0]), cost=-1.0)
    with pytest.raises(ValueError, match="requires a Belief"):
        no_belief.evsi(simulate=lambda ds, _rng: ds["x"])
    with pytest.raises(ValueError, match="at least one variable"):
        dec.evsi(data=xr.Dataset())
    with pytest.raises(ValueError, match="missing"):
        dec.evsi(data=xr.DataArray([1.0, 2.0, 3.0, 4.0], dims=("other",)))
    with pytest.raises(ValueError, match="sample shape"):
        dec.evsi(data=xr.DataArray([1.0, 2.0], dims=("sample",)))
    with pytest.raises(ValueError, match="leading shape"):
        dec.evsi(data=np.ones((2, 2)))
    with pytest.raises(ValueError, match="at least one feature"):
        dec.evsi(data=np.empty((4, 0)))
    with pytest.raises(ValueError, match="at least one feature"):
        dec.evsi(data=xr.DataArray(np.empty((4, 0)), dims=("sample", "feat")))

    r2 = xr.DataArray([0.5], dims=("action",), coords={"action": ["a"]})
    with pytest.raises(ValidationError, match="ess"):
        EVSIResult(
            sense="maximise",
            smoother="penalised_spline(k=10)",
            value=1.0,
            mc_se=0.1,
            ess=0.0,
            current_score=2.0,
            sample_info_score=3.0,
            r_squared=r2,
            n_folds=5,
            n_features=1,
        )
