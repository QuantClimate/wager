# ---
# jupyter:
#   jupytext:
#     default_lexer: python
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Coastal Flood Defence Sizing
#
# Choosing the crest height of a coastal seawall is one of the founding
# applications of quantitative decision analysis under uncertainty, formulated
# after the 1953 North Sea flood by {cite:t}`flood-vandantzig1956economic`.
# Building too low exposes coastal infrastructure to catastrophic overtopping
# damages, whereas building too high locks public capital into concrete that
# may never be tested. Because extreme sea-level records span only a few
# decades, epistemic uncertainty about the upper tail of the storm-surge
# distribution interacts directly with aleatoric weather variability over a
# multi-decade design life.
#
# This case study applies `wager` to 65 years of observed annual maximum sea
# levels from Port Pirie, South Australia, published by
# {cite:t}`flood-coles2001introduction`. Starting from a Bayesian Generalised
# Extreme Value model fitted by Markov chain Monte Carlo, we propagate the full
# joint belief into a positive-loss decision problem, contrast plug-in
# estimation against risk-neutral and risk-averse criteria, enforce a hard
# engineering safety constraint, and run a complete Value of Information
# workflow from EVPI through EVPPI to EVSI and ENBS.
#
# ## Tide-gauge data and Bayesian extreme-value inference
#
# The Port Pirie record comprises 65 annual maximum sea levels in metres above
# chart datum spanning 1923 to 1987, ranging from 3.57 m to 4.69 m. We model
# annual maxima $Y_t$ with a Generalised Extreme Value distribution
# $\text{GEV}(\mu, \sigma, \xi)$ parameterised in unconstrained coordinates
# $(\mu, \log\sigma, \xi)$ with weakly informative normal priors centred at
# $\mu \sim \mathcal{N}(4.0, 1.0^2)$,
# $\log\sigma \sim \mathcal{N}(\log 0.25, 0.5^2)$, and
# $\xi \sim \mathcal{N}(0.0, 0.25^2)$. The prior on the shape parameter $\xi$
# centres on the Gumbel family while allowing both bounded Weibull tails and
# heavy Fréchet tails supported by the gauge record.
#
# Four independent random-walk Metropolis-Hastings chains are initialised near
# the maximum a posteriori estimate and scaled by the inverse Hessian covariance
# to target an acceptance rate near 30%. After 1,000 burn-in steps and thinning
# by 5, we retain 4 chains of 1,000 draws each. By max-stability of the GEV
# family, the 50-year design-horizon maximum sea level $M_{50}$ satisfies
# $M_{50} = \mu + (\sigma / \xi)\{(E / 50)^{-\xi} - 1\}$ for a unit exponential
# draw $E \sim \text{Exp}(1)$, capturing both parameter uncertainty and future
# storm-surge randomness. Alongside the hazard draws, we include epistemic
# uncertainty over total port-town inundation severity `damage_cost` in millions
# of Australian dollars, written AUD m, modelled as a log-normal distribution
# with median AUD 150m and log-scale standard deviation 0.30.
#
# To keep documentation builds fast and deterministic, the resulting
# `xarray.Dataset` is cached on disk and reloaded unless `WAGER_REFIT=1` is set
# in the environment.

# %%
import os
from pathlib import Path

import numpy as np
import xarray as xr
from myst_nb import glue
from scipy.optimize import minimize

import wager

# Port Pirie, South Australia annual maximum sea levels in metres, 1923-1987
# Source: Coles (2001), An Introduction to Statistical Modeling of Extreme Values
# fmt: off
PORT_PIRIE_LEVELS = np.array(
    [
        4.03, 3.83, 3.65, 3.88, 4.01, 4.08, 4.18, 3.80, 4.36, 3.96,
        3.98, 4.69, 3.85, 3.96, 3.85, 3.93, 3.75, 3.63, 3.57, 4.25,
        3.97, 4.05, 4.24, 4.22, 3.73, 4.37, 4.06, 3.71, 3.96, 4.06,
        4.55, 3.79, 3.89, 4.11, 3.85, 3.86, 3.86, 4.21, 4.01, 4.11,
        4.24, 3.96, 4.21, 3.74, 3.85, 3.88, 3.66, 4.11, 3.71, 4.18,
        3.90, 3.78, 3.91, 3.72, 4.00, 3.66, 3.62, 4.33, 4.55, 3.75,
        4.08, 3.90, 3.88, 3.94, 4.33,
    ],
    dtype=np.float64,
)
# fmt: on

CACHE_PATH = (
    Path("docs/tutorials/data/flood_defence_posterior.nc")
    if Path("docs/tutorials").is_dir()
    else Path("data/flood_defence_posterior.nc")
)


def _gev_log_posterior(theta: np.ndarray, obs: np.ndarray) -> float:
    mu, log_sigma, xi = float(theta[0]), float(theta[1]), float(theta[2])
    sigma = float(np.exp(log_sigma))
    z = (obs - mu) / sigma
    if abs(xi) < 1e-7:
        log_lik = float(np.sum(-log_sigma - z - np.exp(-z)))
    else:
        t = 1.0 + xi * z
        if np.any(t <= 0.0):
            return -np.inf
        log_lik = float(
            np.sum(-log_sigma - (1.0 + 1.0 / xi) * np.log(t) - np.power(t, -1.0 / xi))
        )
    log_prior = (
        -0.5 * ((mu - 4.0) / 1.0) ** 2
        - 0.5 * ((log_sigma - np.log(0.25)) / 0.5) ** 2
        - 0.5 * (xi / 0.25) ** 2
    )
    return log_lik + float(log_prior)


def fit_port_pirie_gev(
    obs: np.ndarray,
    *,
    n_chains: int = 4,
    n_draws: int = 1000,
    burnin: int = 1000,
    thin: int = 5,
    horizon_years: int = 50,
    seed: int = 2026,
) -> xr.Dataset:
    opt = minimize(
        lambda th: -_gev_log_posterior(th, obs),
        x0=np.array([3.87, np.log(0.20), -0.05]),
        method="BFGS",
    )
    chol = np.linalg.cholesky(opt.hess_inv) * (2.38 / np.sqrt(3.0))
    rng = np.random.default_rng(seed)
    draws = np.empty((n_chains, n_draws, 3), dtype=np.float64)

    for chain in range(n_chains):
        cur = opt.x + 0.5 * (chol @ rng.normal(size=3))
        while not np.isfinite(_gev_log_posterior(cur, obs)):
            cur = opt.x + 0.2 * (chol @ rng.normal(size=3))
        cur_lp = _gev_log_posterior(cur, obs)
        out_idx = 0
        for step in range(burnin + n_draws * thin):
            prop = cur + chol @ rng.normal(size=3)
            prop_lp = _gev_log_posterior(prop, obs)
            if np.log(rng.random()) < prop_lp - cur_lp:
                cur, cur_lp = prop, prop_lp
            if step >= burnin and (step - burnin) % thin == 0:
                draws[chain, out_idx] = cur
                out_idx += 1

    mu = draws[:, :, 0]
    sigma = np.exp(draws[:, :, 1])
    xi = draws[:, :, 2]

    unit_exp = rng.exponential(scale=1.0, size=(n_chains, n_draws))
    with np.errstate(divide="ignore", invalid="ignore"):
        peak_level = np.where(
            np.abs(xi) < 1e-7,
            mu - sigma * np.log(unit_exp / horizon_years),
            mu + (sigma / xi) * (np.power(unit_exp / horizon_years, -xi) - 1.0),
        )

    damage_cost = rng.lognormal(
        mean=np.log(150.0), sigma=0.30, size=(n_chains, n_draws)
    )
    return xr.Dataset(
        {
            "location": (("chain", "draw"), mu),
            "scale": (("chain", "draw"), sigma),
            "shape": (("chain", "draw"), xi),
            "damage_cost": (("chain", "draw"), damage_cost),
            "peak_level": (("chain", "draw"), peak_level),
        },
        coords={
            "chain": np.arange(n_chains, dtype=np.int32),
            "draw": np.arange(n_draws, dtype=np.int32),
        },
    )


if CACHE_PATH.exists() and os.environ.get("WAGER_REFIT") != "1":
    with xr.open_dataset(CACHE_PATH, engine="scipy") as ds:
        posterior = ds.load()
else:
    posterior = fit_port_pirie_gev(PORT_PIRIE_LEVELS)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    posterior.to_netcdf(CACHE_PATH, engine="scipy")

# %% tags=["remove-input"]
mu_mean = float(posterior["location"].mean())
mu_sd = float(posterior["location"].std())
sigma_mean = float(posterior["scale"].mean())
sigma_sd = float(posterior["scale"].std())
xi_mean = float(posterior["shape"].mean())
xi_sd = float(posterior["shape"].std())
xi_pos_pct = 100.0 * float((posterior["shape"] > 0.0).mean())
peak_mean = float(posterior["peak_level"].mean())
peak_q95 = float(posterior["peak_level"].quantile(0.95))
dmg_mean = float(posterior["damage_cost"].mean())

glue("flood_mu_mean", mu_mean, display=False)
glue("flood_mu_sd", mu_sd, display=False)
glue("flood_sigma_mean", sigma_mean, display=False)
glue("flood_sigma_sd", sigma_sd, display=False)
glue("flood_xi_mean", xi_mean, display=False)
glue("flood_xi_sd", xi_sd, display=False)
glue("flood_xi_pos_pct", xi_pos_pct, display=False)
glue("flood_peak_mean", peak_mean, display=False)
glue("flood_peak_q95", peak_q95, display=False)
glue("flood_dmg_mean", dmg_mean, display=False)

# %% [markdown]
# The MCMC posterior centres at $\mu =$ {glue:text}`flood_mu_mean:.3f` ±
# {glue:text}`flood_mu_sd:.3f` m, $\sigma =$ {glue:text}`flood_sigma_mean:.3f` ±
# {glue:text}`flood_sigma_sd:.3f` m, and $\xi =$ {glue:text}`flood_xi_mean:.3f` ±
# {glue:text}`flood_xi_sd:.3f`. Although the point estimate of $\xi$ sits
# slightly below zero, {glue:text}`flood_xi_pos_pct:.1f`% of posterior draws
# fall in the heavy-tailed $\xi > 0$ region. As a result, while the expected
# 50-year maximum sea level is {glue:text}`flood_peak_mean:.2f` m, its 95th
# percentile reaches {glue:text}`flood_peak_q95:.2f` m.
#
# ## Belief ingestion and the positive-loss decision model
#
# We wrap the cached `xarray.Dataset` directly via `wager.Belief.from_dataset`,
# preserving its `("chain", "draw")` sampling structure for downstream
# split-chain effective sample size, written ESS, and Monte Carlo standard
# error calculations following {cite:t}`flood-vehtari2021rank`. Analysts using
# PyMC, NumPyro, or Stan can pass their outputs identically via
# `wager.Belief.from_datatree` or `wager.Belief.from_inferencedata`.
#
# The authority evaluates six discrete seawall crest heights from 4.6 m to
# 6.1 m in 0.3 m increments. Capital construction expenditure rises convexly
# above a 4.4 m baseline embankment as
# $C(h) = 6 + 12(h - 4.4) + 10(h - 4.4)^2$ in AUD m, ranging from AUD 8.80m at
# 4.6 m to AUD 55.30m at 6.1 m. Whenever the 50-year peak water level $M_{50}$
# exceeds the crest height $h$, overtopping triggers an immediate breach shock
# of 40% of `damage_cost` plus depth-dependent inundation scaling up to full
# asset loss with characteristic depth 0.4 m. Passing `loss=defence_loss`
# constructs a `Decision` with sense `minimise` so every reported score, tail
# loss, and regret stays in native positive AUD m.

# %%
belief = wager.Belief.from_dataset(posterior)
crest_heights = [4.6, 4.9, 5.2, 5.5, 5.8, 6.1]


def defence_loss(height: float, draws: xr.Dataset) -> xr.DataArray:
    capex = 6.0 + 12.0 * (height - 4.4) + 10.0 * (height - 4.4) ** 2
    excess = np.maximum(draws["peak_level"] - height, 0.0)
    overtopped = draws["peak_level"] > height
    damage_frac = xr.where(
        overtopped,
        0.40 + 0.60 * (1.0 - np.exp(-excess / 0.4)),
        0.0,
    )
    return capex + draws["damage_cost"] * damage_frac


decision = wager.Decision(
    belief,
    actions=crest_heights,
    loss=defence_loss,
)

# %% [markdown]
# ## Why plug-in point estimates under-build
#
# A common shortcut substitutes posterior means into the engineering loss
# formula before optimising. Because the mean 50-year surge is
# {glue:text}`flood_peak_mean:.2f` m, any wall taller than
# {glue:text}`flood_peak_mean:.2f` m incurs zero flood damage under a plug-in
# evaluation, ignoring the skewed right tail of storm surges. Solving the
# Bayesian decision problem under `wager.ExpectedValue()` integrates loss over
# all 4,000 posterior-predictive draws instead.

# %%
ev_result = decision.solve(wager.ExpectedValue())
ev_result

# %% tags=["remove-input"]
plugin_ds = xr.Dataset(
    {
        "peak_level": float(posterior["peak_level"].mean()),
        "damage_cost": float(posterior["damage_cost"].mean()),
    }
)
plugin_losses = {h: float(defence_loss(h, plugin_ds)) for h in crest_heights}
plugin_best = min(plugin_losses, key=lambda h: plugin_losses[h])
plugin_apparent = plugin_losses[plugin_best]
plugin_true_ev = float(ev_result.table["score"].sel(action=plugin_best))
plugin_true_se = float(ev_result.table["mc_se"].sel(action=plugin_best))
plugin_penalty = float(ev_result.table["diff"].sel(action=plugin_best))
plugin_penalty_se = float(ev_result.table["diff_se"].sel(action=plugin_best))

ev_best = float(ev_result.best_action)
ev_best_score = float(ev_result.best_score)
ev_best_se = float(ev_result.table["mc_se"].sel(action=ev_best))
ev_runner_diff = float(ev_result.table["diff"].sel(action=5.5))
ev_runner_se = float(ev_result.table["diff_se"].sel(action=5.5))
ev_best_ess = float(ev_result.table["ess"].sel(action=ev_best))

glue("flood_plugin_best", plugin_best, display=False)
glue("flood_plugin_apparent", plugin_apparent, display=False)
glue("flood_plugin_true_ev", plugin_true_ev, display=False)
glue("flood_plugin_true_se", plugin_true_se, display=False)
glue("flood_plugin_penalty", plugin_penalty, display=False)
glue("flood_plugin_penalty_se", plugin_penalty_se, display=False)
glue("flood_ev_best", ev_best, display=False)
glue("flood_ev_best_score", ev_best_score, display=False)
glue("flood_ev_best_se", ev_best_se, display=False)
glue("flood_ev_runner_diff", ev_runner_diff, display=False)
glue("flood_ev_runner_se", ev_runner_se, display=False)
glue("flood_ev_best_ess", ev_best_ess, display=False)

# %% [markdown]
# Plugging in the posterior means selects a {glue:text}`flood_plugin_best:.1f` m
# seawall at an apparent cost of AUD {glue:text}`flood_plugin_apparent:.2f`m
# because {glue:text}`flood_plugin_best:.1f` m clears the
# {glue:text}`flood_peak_mean:.2f` m mean surge. Evaluated across the full
# belief, however, that {glue:text}`flood_plugin_best:.1f` m design carries a
# true expected 50-year loss of AUD {glue:text}`flood_plugin_true_ev:.2f`m ±
# AUD {glue:text}`flood_plugin_true_se:.2f`m. Integrating over uncertainty lifts
# the risk-neutral choice to {glue:text}`flood_ev_best:.1f` m with an expected
# loss of AUD {glue:text}`flood_ev_best_score:.2f`m ±
# AUD {glue:text}`flood_ev_best_se:.2f`m, saving
# AUD {glue:text}`flood_plugin_penalty:.2f`m ±
# AUD {glue:text}`flood_plugin_penalty_se:.2f`m relative to the plug-in design
# and beating the 5.5 m runner-up by AUD {glue:text}`flood_ev_runner_diff:.2f`m ±
# AUD {glue:text}`flood_ev_runner_se:.2f`m with a split-chain ESS of
# {glue:text}`flood_ev_best_ess:.0f`.
#
# ## Risk preferences and regulatory safety standards
#
# Public flood-risk authorities rarely rely on risk-neutral expectations alone
# because a single overtopping failure can overwhelm municipal budgets. We
# compare `ExpectedValue()` against three progressively more cautious criteria:
# the Constant Absolute Risk Aversion certainty equivalent of
# {cite:t}`flood-pratt1964risk` with risk tolerance AUD 50m, a convex `MeanCVaR`
# blend placing equal weight on expected loss and the worst 5% tail, and pure
# `CVaR(alpha=0.05)` following {cite:t}`flood-rockafellar2000cvar`.

# %%
risk_criteria = [
    wager.ExpectedValue(),
    wager.CARA.from_risk_tolerance(tolerance=50.0),
    wager.MeanCVaR(alpha=0.05, risk_weight=0.5),
    wager.CVaR(alpha=0.05),
]
unconstrained = decision.compare(risk_criteria)
unconstrained

# %% tags=["remove-input"]
cara_best = float(unconstrained.winners["cara(0.02)"])
mcvar_best = float(unconstrained.winners["mean_cvar(0.05, w=0.5)"])
cvar_best = float(unconstrained.winners["cvar(0.05)"])
cvar_52 = float(unconstrained.table["score"].sel(criterion="cvar(0.05)", action=5.2))
cvar_61 = float(unconstrained.table["score"].sel(criterion="cvar(0.05)", action=6.1))
cvar_drop = cvar_52 - cvar_61

glue("flood_cara_best", cara_best, display=False)
glue("flood_mcvar_best", mcvar_best, display=False)
glue("flood_cvar_best", cvar_best, display=False)
glue("flood_cvar_52", cvar_52, display=False)
glue("flood_cvar_61", cvar_61, display=False)
glue("flood_cvar_drop", cvar_drop, display=False)

# %% [markdown]
# The four criteria trace a monotonic staircase of crest heights as tail
# aversion intensifies: `ExpectedValue` selects {glue:text}`flood_ev_best:.1f` m,
# `CARA` with AUD 50m tolerance selects {glue:text}`flood_cara_best:.1f` m,
# `MeanCVaR(0.05, w=0.5)` selects {glue:text}`flood_mcvar_best:.1f` m, and pure
# `CVaR(0.05)` selects {glue:text}`flood_cvar_best:.1f` m. Moving from the
# risk-neutral 5.2 m wall to the 6.1 m wall cuts average loss in the worst 5%
# of 50-year scenarios from AUD {glue:text}`flood_cvar_52:.2f`m to
# AUD {glue:text}`flood_cvar_61:.2f`m, a tail reduction of
# AUD {glue:text}`flood_cvar_drop:.2f`m.
#
# Coastal design codes frequently couple economic optimisation with an explicit
# safety standard limiting the probability of catastrophic failure over the
# design horizon. Because the tallest candidate embankment costs AUD 55.30m to
# construct, total 50-year loss exceeds AUD 65m if and only if an overtopping
# breach occurs. Under `loss=` framing, `wager.ThresholdProbability(threshold=65.0)`
# evaluates the exact breach probability $\mathbb{P}(\text{loss} > 65)$, and
# wrapping it in `wager.Constraint(..., upper=0.05)` enforces a maximum 5%
# exceedance probability over 50 years, corresponding roughly to a
# 1-in-1,000-year annual protection level.

# %%
breach_prob = decision.solve(wager.ThresholdProbability(threshold=65.0))
safety_standard = wager.Constraint(
    wager.ThresholdProbability(threshold=65.0),
    upper=0.05,
)
constrained = decision.compare(risk_criteria, constraints=[safety_standard])
constrained

# %% tags=["remove-input"]
p_breach_49 = 100.0 * float(breach_prob.table["score"].sel(action=4.9))
p_breach_52 = 100.0 * float(breach_prob.table["score"].sel(action=5.2))
p_breach_55 = 100.0 * float(breach_prob.table["score"].sel(action=5.5))
const_ev_best = float(constrained.winners["expected_value"])
const_ev_score = float(
    constrained.table["score"].sel(criterion="expected_value", action=const_ev_best)
)
compliance_premium = const_ev_score - ev_best_score

glue("flood_p_breach_49", p_breach_49, display=False)
glue("flood_p_breach_52", p_breach_52, display=False)
glue("flood_p_breach_55", p_breach_55, display=False)
glue("flood_const_ev_best", const_ev_best, display=False)
glue("flood_const_ev_score", const_ev_score, display=False)
glue("flood_compliance_premium", compliance_premium, display=False)

# %% [markdown]
# The 5% safety constraint eliminates 4.6 m, 4.9 m with a
# {glue:text}`flood_p_breach_49:.1f`% breach probability, and the unconstrained
# risk-neutral winner 5.2 m with a {glue:text}`flood_p_breach_52:.1f`% breach
# probability. Under the constraint, `ExpectedValue` shifts upward to
# {glue:text}`flood_const_ev_best:.1f` m where catastrophic breach probability
# drops to {glue:text}`flood_p_breach_55:.1f`%, quantifying the expected-loss
# compliance premium at AUD {glue:text}`flood_compliance_premium:.2f`m. The three
# risk-averse criteria already satisfy the safety standard and keep their
# unconstrained winners.
#
# ## Value of Information: EVPI, EVPPI, and study valuation
#
# Before pouring concrete, the port authority can invest in additional research
# to narrow uncertainty. Following {cite:t}`flood-raiffa1961applied`, we begin
# with the Expected Value of Perfect Information under both `ExpectedValue()`
# and `MeanCVaR(alpha=0.05, risk_weight=0.5)`. Because both criteria are
# cash-invariant, `Decision.evpi` reports the exact willingness to pay in AUD m
# for complete foresight prior to construction.

# %%
evpi_ev = decision.evpi()
evpi_ev

# %%
evpi_risk = decision.evpi(wager.MeanCVaR(alpha=0.05, risk_weight=0.5))
evpi_risk

# %% tags=["remove-input"]
glue("flood_evpi_ev", float(evpi_ev.value), display=False)
glue("flood_evpi_ev_se", float(evpi_ev.mc_se), display=False)
glue("flood_evpi_perf", float(evpi_ev.perfect_info_score), display=False)
glue("flood_evpi_risk", float(evpi_risk.value), display=False)
glue("flood_evpi_risk_se", float(evpi_risk.mc_se), display=False)

# %% [markdown]
# Eliminating all uncertainty before choosing the crest height would cut
# expected loss from AUD {glue:text}`flood_ev_best_score:.2f`m to
# AUD {glue:text}`flood_evpi_perf:.2f`m, yielding a risk-neutral EVPI of
# AUD {glue:text}`flood_evpi_ev:.2f`m ± AUD {glue:text}`flood_evpi_ev_se:.2f`m.
# Under `MeanCVaR(0.05, w=0.5)`, risk-aware EVPI climbs to
# AUD {glue:text}`flood_evpi_risk:.2f`m ± AUD {glue:text}`flood_evpi_risk_se:.2f`m
# because avoiding extreme tail realisations carries extra value for a
# risk-averse planner.
#
# Total EVPI bundles irreducible future storm-surge randomness together with
# reducible parameter uncertainty. To identify which uncertain quantities
# actually govern the choice of seawall height, we compute cross-fitted EVPPI
# following {cite:t}`flood-strong2014estimating` for three subsets: all three
# GEV hazard parameters `["location", "scale", "shape"]`, the tail index
# `"shape"` alone, and the economic vulnerability parameter `"damage_cost"`.

# %%
evppi_hazard = decision.evppi(["location", "scale", "shape"])
evppi_hazard

# %%
evppi_shape = decision.evppi("shape")
evppi_shape

# %%
evppi_damage = decision.evppi("damage_cost")
evppi_damage

# %% tags=["remove-input"]
evppi_haz_val = float(evppi_hazard.value)
evppi_haz_se = float(evppi_hazard.mc_se)
evppi_shp_val = float(evppi_shape.value)
evppi_shp_se = float(evppi_shape.mc_se)
evppi_dmg_val = float(evppi_damage.value)
evppi_dmg_se = float(evppi_damage.mc_se)
shape_share_pct = 100.0 * evppi_shp_val / evppi_haz_val

glue("flood_evppi_haz", evppi_haz_val, display=False)
glue("flood_evppi_haz_se", evppi_haz_se, display=False)
glue("flood_evppi_shp", evppi_shp_val, display=False)
glue("flood_evppi_shp_se", evppi_shp_se, display=False)
glue("flood_evppi_dmg", evppi_dmg_val, display=False)
glue("flood_evppi_dmg_se", evppi_dmg_se, display=False)
glue("flood_shape_share_pct", shape_share_pct, display=False)

# %% [markdown]
# Resolving the three GEV hazard parameters is worth
# AUD {glue:text}`flood_evppi_haz:.2f`m ± AUD {glue:text}`flood_evppi_haz_se:.2f`m,
# and learning the tail shape parameter `shape` alone accounts for
# AUD {glue:text}`flood_evppi_shp:.2f`m ± AUD {glue:text}`flood_evppi_shp_se:.2f`m,
# or {glue:text}`flood_shape_share_pct:.0f`% of the entire hazard value. By
# contrast, resolving `damage_cost` yields an EVPPI of
# AUD {glue:text}`flood_evppi_dmg:.2f`m ± AUD {glue:text}`flood_evppi_dmg_se:.2f`m,
# centred on zero thanks to chain-aware cross-fitting. With 65 years of local
# tide-gauge records already pinning down location and scale, the high-value
# research target is the upper-tail shape of extreme surges rather than
# additional property-valuation surveys.
#
# We now evaluate two concrete data-collection proposals using regression-based
# EVSI following {cite:t}`flood-strong2015estimating`. Both proposals pool
# independent equivalent station-years of extreme sea-level records from
# regional storm-surge reanalysis and neighbouring Spencer Gulf gauges,
# summarised by their sample first L-moment, second L-moment, and L-skewness
# following {cite:t}`flood-hosking1990lmoments`, which directly inform GEV
# location, scale, and tail shape. The first proposal is a compact regional
# reanalysis pooling 150 station-years at a cost of AUD 0.60m; the second is a
# full-basin instrumented monitoring and palaeo-flood programme delivering 400
# equivalent station-years at a cost of AUD 3.50m.


# %%
def make_regional_surge_study(n_station_years: int):
    def simulate_lmoments(ds: xr.Dataset, gen: np.random.Generator) -> np.ndarray:
        mu_s = ds["location"].values[..., None]
        sig_s = ds["scale"].values[..., None]
        xi_s = ds["shape"].values[..., None]
        unit_exp = gen.exponential(
            scale=1.0, size=(*ds["location"].shape, n_station_years)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            obs = np.where(
                np.abs(xi_s) < 1e-7,
                mu_s - sig_s * np.log(unit_exp),
                mu_s + (sig_s / xi_s) * (np.power(unit_exp, -xi_s) - 1.0),
            )
        ordered = np.sort(obs, axis=-1)
        idx = np.arange(n_station_years, dtype=np.float64)
        b0 = np.mean(ordered, axis=-1)
        b1 = np.mean(ordered * (idx / (n_station_years - 1)), axis=-1)
        b2 = np.mean(
            ordered
            * (idx * (idx - 1) / ((n_station_years - 1) * (n_station_years - 2))),
            axis=-1,
        )
        l2 = 2.0 * b1 - b0
        l3 = 6.0 * b2 - 6.0 * b1 + b0
        t3 = l3 / np.maximum(l2, 1e-9)
        return np.stack([b0, l2, t3], axis=-1)

    return simulate_lmoments


study_regional = decision.evsi(
    simulate=make_regional_surge_study(n_station_years=150),
    seed=42,
    cost=0.60,
)
study_regional

# %%
study_basin = decision.evsi(
    simulate=make_regional_surge_study(n_station_years=400),
    seed=42,
    cost=3.50,
)
study_basin

# %% tags=["remove-input"]
evsi_reg = float(study_regional.value)
evsi_reg_se = float(study_regional.mc_se)
enbs_reg = float(study_regional.net_benefit or 0.0)
evsi_bas = float(study_basin.value)
evsi_bas_se = float(study_basin.mc_se)
enbs_bas = float(study_basin.net_benefit or 0.0)
marginal_gain = evsi_bas - evsi_reg

glue("flood_evsi_reg", evsi_reg, display=False)
glue("flood_evsi_reg_se", evsi_reg_se, display=False)
glue("flood_enbs_reg", enbs_reg, display=False)
glue("flood_evsi_bas", evsi_bas, display=False)
glue("flood_evsi_bas_se", evsi_bas_se, display=False)
glue("flood_enbs_bas", enbs_bas, display=False)
glue("flood_marginal_gain", marginal_gain, display=False)

# %% [markdown]
# The compact regional reanalysis costing AUD 0.60m delivers an EVSI of
# AUD {glue:text}`flood_evsi_reg:.2f`m ± AUD {glue:text}`flood_evsi_reg_se:.2f`m
# and a positive ENBS of AUD {glue:text}`flood_enbs_reg:.2f`m, justifying funding
# before finalising the seawall height. Expanding to the 400 station-year
# basin programme raises EVSI to AUD {glue:text}`flood_evsi_bas:.2f`m ±
# AUD {glue:text}`flood_evsi_bas_se:.2f`m, approaching the
# AUD {glue:text}`flood_evppi_haz:.2f`m hazard EVPPI ceiling, yet pushes ENBS to
# AUD {glue:text}`flood_enbs_bas:.2f`m because the additional AUD 2.90m spend
# buys only AUD {glue:text}`flood_marginal_gain:.2f`m in extra decision value.
#
# ## References
#
# ```{bibliography}
# :keyprefix: flood-
# :filter: docname in docnames
# ```
