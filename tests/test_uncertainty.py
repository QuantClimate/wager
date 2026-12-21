"""Tests for chain-aware ESS, influence-function MCSE, and paired CRN contrasts."""

from __future__ import annotations

from typing import Literal

import numpy as np
import xarray as xr

from wager import (
    CARA,
    Belief,
    CashInvariantCriterion,
    CVaR,
    Decision,
    DifferentiableCriterion,
    ExpectedValue,
    MeanCVaR,
    ThresholdProbability,
    from_callable,
)


def _ar1_chains(
    rng: np.random.Generator,
    *,
    n_chains: int = 4,
    n_draws: int = 400,
    phi: float = 0.85,
) -> np.ndarray:
    x = np.zeros((n_chains, n_draws), dtype=np.float64)
    scale = np.sqrt(1.0 - phi**2)
    for t in range(1, n_draws):
        x[:, t] = phi * x[:, t - 1] + rng.normal(0.0, scale, size=n_chains)
    return x


def test_autocorrelated_chains_reduce_ess_and_inflate_mcse() -> None:
    rng = np.random.default_rng(123)
    iid = rng.normal(0.0, 1.0, size=(4, 400))
    corr = _ar1_chains(rng, n_chains=4, n_draws=400, phi=0.85)

    res_iid = Decision.from_payoffs({"a": iid}).solve(ExpectedValue())
    res_corr = Decision.from_payoffs({"a": corr}).solve(ExpectedValue())

    ess_iid = float(res_iid.table["ess"].sel(action="a"))
    ess_corr = float(res_corr.table["ess"].sel(action="a"))
    se_iid = float(res_iid.table["mc_se"].sel(action="a"))
    se_corr = float(res_corr.table["mc_se"].sel(action="a"))

    assert ess_corr < 0.25 * ess_iid
    assert se_corr > 2.0 * se_iid


def test_paired_crn_diff_se_tighter_than_marginal_mc_se() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(100.0, 20.0, size=(4, 500))
    # Two highly correlated actions differing by a tight +1.0 +/- 0.1 shift
    a = base
    b = base + rng.normal(1.0, 0.1, size=(4, 500))

    problem = Decision.from_payoffs({"a": a, "b": b})
    criteria = (
        ExpectedValue(),
        CVaR(alpha=0.10),
        MeanCVaR(alpha=0.10, risk_weight=0.5),
        CARA(risk_aversion=0.02),
    )
    for crit in criteria:
        res = problem.solve(crit)
        assert res.best_action == "b"
        assert float(res.table["diff"].sel(action="b")) == 0.0
        assert float(res.table["diff_se"].sel(action="b")) == 0.0
        marginal_se = float(res.table["mc_se"].sel(action="a"))
        paired_se = float(res.table["diff_se"].sel(action="a"))
        assert paired_se < 0.1 * marginal_se


def test_constant_action_and_custom_criterion_bootstrap() -> None:
    rng = np.random.default_rng(9)
    safe = np.full((2, 200), 5.0)
    risky = rng.normal(6.0, 3.0, size=(2, 200))
    problem = Decision.from_payoffs({"safe": safe, "risky": risky})

    ev = problem.solve()
    assert float(ev.table["mc_se"].sel(action="safe")) == 0.0
    assert float(ev.table["ess"].sel(action="safe")) == 400.0

    median = from_callable(lambda p: p.median(dim="sample"), name="median")
    res_custom = problem.solve(median)
    assert float(res_custom.table["mc_se"].sel(action="safe")) == 0.0
    assert float(res_custom.table["mc_se"].sel(action="risky")) > 0.0
    assert float(res_custom.table["diff_se"].sel(action="safe")) > 0.0
    assert np.all(np.isnan(res_custom.table["ess"].values))


def test_evpi_uses_chain_aware_ess() -> None:
    rng = np.random.default_rng(11)
    latent = _ar1_chains(rng, n_chains=4, n_draws=300, phi=0.8)
    ds = xr.Dataset({"z": (("chain", "draw"), latent)})
    problem = Decision(
        Belief.from_dataset(ds),
        actions=["pos", "neg"],
        payoff=lambda a, d: d["z"] if a == "pos" else -d["z"],
    )
    for crit in (
        None,
        CVaR(alpha=0.10),
        MeanCVaR(alpha=0.10, risk_weight=0.5),
        CARA(risk_aversion=0.2),
    ):
        res = problem.evpi(crit)
        assert res.value > 0.0
        assert res.mc_se > 0.0
        assert res.ess < problem.n_samples

    # Custom non-differentiable cash-invariant criterion falls back to paired bootstrap
    class _CashInvariantMedian:
        @property
        def name(self) -> str:
            return "median"

        @property
        def is_cash_invariant(self) -> Literal[True]:
            return True

        def score(self, payoffs: xr.DataArray) -> xr.DataArray:
            return payoffs.median(dim="sample")

    med = _CashInvariantMedian()
    assert isinstance(med, CashInvariantCriterion)
    assert not isinstance(med, DifferentiableCriterion)

    res_mcmc = problem.evpi(med)
    assert res_mcmc.criterion == "median"
    assert res_mcmc.value > 0.0
    assert res_mcmc.mc_se > 0.0
    assert np.isnan(res_mcmc.ess)

    res_1d = Decision.from_payoffs(
        {"pos": latent.ravel(), "neg": -latent.ravel()}
    ).evpi(med)
    assert res_1d.mc_se > 0.0
    assert np.isnan(res_1d.ess)


def test_custom_differentiable_criterion_uses_influence_seam() -> None:
    class _ShiftedMean:
        @property
        def name(self) -> str:
            return "shifted_mean"

        def score(self, payoffs: xr.DataArray) -> xr.DataArray:
            return payoffs.mean(dim="sample") + 1.0

        def influence(self, payoffs: xr.DataArray) -> xr.DataArray:
            return payoffs - payoffs.mean(dim="sample")

    crit = _ShiftedMean()
    assert isinstance(crit, DifferentiableCriterion)

    rng = np.random.default_rng(19)
    problem = Decision.from_payoffs(
        {"a": rng.normal(0.0, 1.0, size=(2, 200)), "b": np.ones((2, 200))}
    )
    res = problem.solve(crit)
    ev = problem.solve(ExpectedValue())
    np.testing.assert_allclose(res.table["ess"].values, ev.table["ess"].values)
    np.testing.assert_allclose(res.table["mc_se"].values, ev.table["mc_se"].values)


def test_threshold_probability_bernoulli_se_and_mcmc_ess() -> None:
    rng = np.random.default_rng(31)
    draws_1d = rng.normal(0.0, 1.0, size=500)
    tp = ThresholdProbability(threshold=0.5)

    # Exact Bernoulli SE on 1D i.i.d. draws (both payoff and loss framing)
    res_payoff = Decision.from_payoffs({"a": draws_1d}).solve(tp)
    p_hat = float(np.mean(draws_1d >= 0.5))
    expected_se = float(np.sqrt(p_hat * (1.0 - p_hat) / (len(draws_1d) - 1)))
    assert np.isclose(float(res_payoff.table["score"].sel(action="a")), p_hat)
    assert np.isclose(float(res_payoff.table["mc_se"].sel(action="a")), expected_se)
    assert np.isclose(float(res_payoff.table["ess"].sel(action="a")), 500.0)

    res_loss = Decision.from_losses({"a": draws_1d}).solve(tp)
    p_breach = float(np.mean(draws_1d > 0.5))
    expected_loss_se = float(np.sqrt(p_breach * (1.0 - p_breach) / (len(draws_1d) - 1)))
    assert np.isclose(float(res_loss.table["score"].sel(action="a")), p_breach)
    assert np.isclose(float(res_loss.table["mc_se"].sel(action="a")), expected_loss_se)

    # Chain-aware split-ESS and inflated MCSE on autocorrelated 2D chains
    iid_2d = rng.normal(0.0, 1.0, size=(4, 400))
    corr_2d = _ar1_chains(rng, n_chains=4, n_draws=400, phi=0.85)
    const_2d = np.full((4, 400), 10.0)

    r_iid = Decision.from_losses({"a": iid_2d, "const": const_2d}).solve(tp)
    r_corr = Decision.from_losses({"a": corr_2d}).solve(tp)
    assert float(r_corr.table["ess"].sel(action="a")) < 0.3 * float(
        r_iid.table["ess"].sel(action="a")
    )
    assert float(r_corr.table["mc_se"].sel(action="a")) > 1.8 * float(
        r_iid.table["mc_se"].sel(action="a")
    )
    assert float(r_iid.table["mc_se"].sel(action="const")) == 0.0
    assert float(r_iid.table["ess"].sel(action="const")) == 1600.0

    # Paired CRN diff_se tighter than marginal mc_se under loss framing
    base = rng.normal(100.0, 20.0, size=(4, 500))
    loss_problem = Decision.from_losses({"a": base + 2.0, "b": base})
    res_paired = loss_problem.solve(ThresholdProbability(threshold=100.0))
    assert res_paired.best_action == "b"
    assert float(res_paired.table["diff"].sel(action="b")) == 0.0
    assert float(res_paired.table["diff_se"].sel(action="b")) == 0.0
    assert float(res_paired.table["diff_se"].sel(action="a")) < float(
        res_paired.table["mc_se"].sel(action="a")
    )
