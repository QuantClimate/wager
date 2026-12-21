"""Tests for chain-aware ESS, influence-function MCSE, and paired CRN contrasts."""

from __future__ import annotations

import numpy as np
import xarray as xr

from wager import (
    CARA,
    Belief,
    CVaR,
    Decision,
    DifferentiableCriterion,
    ExpectedValue,
    MeanCVaR,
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
    res = problem.evpi()
    assert res.value > 0.0
    assert res.mc_se > 0.0
    assert res.ess < problem.n_samples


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
