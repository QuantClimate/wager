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
# # A/B Feature Rollout and Experiment Sizing
#
# Product teams routinely treat an online controlled experiment as a binary
# hypothesis test: ship to every user if the two-sided $p$-value falls below
# 0.05, and discard the feature otherwise. As {cite:t}`ab-kohavi2020trustworthy`
# and {cite:t}`ab-feit2019test` emphasise, significance against zero lift does
# not answer the operational question facing the team. Shipping a checkout
# redesign incurs fixed engineering migration costs and ongoing support load,
# intermediate traffic exposures exist between holding back and full launch, and
# extending the experiment trades delayed revenue against sharper conversion
# estimates.
#
# This case study walks through a complete Bayesian decision workflow in `wager`
# for an illustrative subscription-checkout pilot experiment. Starting from raw
# conversion counts, historical subscriber margins, and past release costs, we
# fit a joint Bayesian model via four-chain Markov chain Monte Carlo, or MCMC,
# evaluate candidate rollout actions across risk preferences and a break-even
# constraint, and size a potential test extension using Value of Information.
#
# ## Pilot data and Bayesian inference
#
# Suppose a subscription software product receives 10,000 checkout visitors per
# week, or 130,000 over a 13-week quarter. In a one-week pilot splitting traffic
# evenly between the existing multi-step checkout and a redesigned single-page
# variant, control records 210 paid conversions out of 5,000 visitors and
# variant records 252 conversions out of 5,000 visitors. Alongside the pilot,
# finance provides log-normal net contribution margin observations in pounds
# from 24 recent annual subscriber cohorts, and platform engineering supplies
# quarterly post-launch operations costs in thousands of pounds from 8 prior
# billing migrations.
#
# We model the five unknown quantities jointly on an unconstrained scale:
# baseline control log-odds $\alpha$, log-odds treatment lift $\tau$, log-margin
# location $\mu_m$ and log-scale $\log \sigma_m$, and mean quarterly operations
# cost $\mu_{\text{ops}}$. The treatment lift carries a zero-centred sceptical
# prior $\tau \sim \mathcal{N}(0, 0.25^2)$, reflecting historical experience
# that most checkout changes yield modest relative effects, while control
# conversion rate is centred at 4.4% on the logit scale. Following
# {cite:t}`ab-gelman2013bayesian`, we locate the posterior mode and curvature
# numerically and run four independent Laplace-calibrated random-walk
# Metropolis-Hastings chains, storing 1,000 post-warmup draws per chain in an
# `xarray.Dataset` cached to NetCDF. Setting `WAGER_REFIT=1` re-runs the sampler
# from scratch.

# %%
import os
from pathlib import Path

import numpy as np
import xarray as xr
from myst_nb import glue
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm

import wager

N_CONTROL, K_CONTROL = 5_000, 210
N_VARIANT, K_VARIANT = 5_000, 252
HISTORICAL_LOG_MARGINS = np.random.default_rng(107).normal(np.log(145.0), 0.38, size=24)
PAST_OPS_COSTS_K = np.array([15.4, 21.8, 24.5, 17.9, 28.2, 19.6, 23.1, 16.5])

CACHE_PATH = (
    Path("docs/tutorials/data/ab_rollout_posterior.nc")
    if Path("docs/tutorials").is_dir()
    else Path("data/ab_rollout_posterior.nc")
)


def _log_posterior(theta: np.ndarray) -> float:
    alpha, tau, mu_m, log_sig_m, mu_ops = theta
    if abs(alpha) > 15.0 or abs(tau) > 10.0 or abs(log_sig_m) > 5.0 or mu_ops < 0.0:
        return -np.inf
    ll_c = K_CONTROL * alpha - N_CONTROL * np.logaddexp(0.0, alpha)
    ll_v = K_VARIANT * (alpha + tau) - N_VARIANT * np.logaddexp(0.0, alpha + tau)
    sig_m = np.exp(log_sig_m)
    ll_m = -len(HISTORICAL_LOG_MARGINS) * log_sig_m - 0.5 * float(
        np.sum(((HISTORICAL_LOG_MARGINS - mu_m) / sig_m) ** 2)
    )
    ll_ops = -0.5 * float(np.sum(((PAST_OPS_COSTS_K - mu_ops) / 5.0) ** 2))
    lp = (
        -0.5 * ((alpha - float(logit(0.044))) / 0.5) ** 2
        - 0.5 * (tau / 0.25) ** 2
        - 0.5 * ((mu_m - np.log(140.0)) / 0.35) ** 2
        - 0.5 * ((log_sig_m - np.log(0.35)) / 0.35) ** 2
        - 0.5 * ((mu_ops - 20.0) / 8.0) ** 2
    )
    return float(ll_c + ll_v + ll_m + ll_ops + lp)


def fit_pilot_model(
    n_chains: int = 4,
    n_warmup: int = 1_000,
    n_draws: int = 1_000,
    thin: int = 5,
    seed: int = 2026,
) -> xr.Dataset:
    init = np.array([float(logit(0.044)), 0.15, np.log(145.0), np.log(0.35), 20.0])
    mode = minimize(lambda x: -_log_posterior(x), init, method="BFGS").x

    dim, eps = len(init), 1e-4
    eye = np.eye(dim) * eps
    hess = np.zeros((dim, dim), dtype=np.float64)
    f0 = _log_posterior(mode)
    for i in range(dim):
        hess[i, i] = (
            _log_posterior(mode + eye[i]) - 2.0 * f0 + _log_posterior(mode - eye[i])
        ) / eps**2
        for j in range(i + 1, dim):
            hess[i, j] = hess[j, i] = (
                _log_posterior(mode + eye[i] + eye[j])
                - _log_posterior(mode + eye[i] - eye[j])
                - _log_posterior(mode - eye[i] + eye[j])
                + _log_posterior(mode - eye[i] - eye[j])
            ) / (4.0 * eps**2)

    cov = np.linalg.inv(-hess)
    chol = np.linalg.cholesky(0.5 * (cov + cov.T)) * (2.38 / np.sqrt(dim))

    rng = np.random.default_rng(seed)
    samples = np.empty((n_chains, n_draws, dim), dtype=np.float64)
    accepted = 0
    for c in range(n_chains):
        curr = mode + rng.normal(size=dim) @ chol.T
        curr_lp = _log_posterior(curr)
        for step in range(n_warmup + n_draws * thin):
            prop = curr + rng.normal(size=dim) @ chol.T
            prop_lp = _log_posterior(prop)
            if np.log(rng.random()) < prop_lp - curr_lp:
                curr, curr_lp = prop, prop_lp
                if step >= n_warmup:
                    accepted += 1
            if step >= n_warmup and (step - n_warmup) % thin == 0:
                samples[c, (step - n_warmup) // thin] = curr

    p_control = expit(samples[:, :, 0])
    p_variant = expit(samples[:, :, 0] + samples[:, :, 1])
    margin = np.exp(samples[:, :, 2] + 0.5 * np.exp(2.0 * samples[:, :, 3]))
    return xr.Dataset(
        {
            "p_control": (("chain", "draw"), p_control),
            "p_variant": (("chain", "draw"), p_variant),
            "lift": (("chain", "draw"), p_variant - p_control),
            "margin": (("chain", "draw"), margin),
            "ops_cost": (("chain", "draw"), samples[:, :, 4]),
        },
        coords={
            "chain": np.arange(n_chains, dtype=np.int32),
            "draw": np.arange(n_draws, dtype=np.int32),
        },
        attrs={"acceptance_rate": accepted / (n_chains * n_draws * thin)},
    )


if CACHE_PATH.exists() and os.environ.get("WAGER_REFIT") != "1":
    with xr.open_dataset(CACHE_PATH, engine="scipy") as ds:
        posterior = ds.load()
else:
    posterior = fit_pilot_model()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    posterior.to_netcdf(CACHE_PATH, engine="scipy")


# %% tags=["remove-input"]
def _fmt_gbp_k(val: float) -> str:
    return f"-£{abs(val):.2f}k" if round(val, 2) < 0 else f"£{abs(val):.2f}k"


p_pool = (K_CONTROL + K_VARIANT) / (N_CONTROL + N_VARIANT)
se_pool = float(np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / N_CONTROL + 1.0 / N_VARIANT)))
raw_lift = K_VARIANT / N_VARIANT - K_CONTROL / N_CONTROL
z_stat = raw_lift / se_pool

for key, val in {
    "ab_raw_lift_pp": 100.0 * raw_lift,
    "ab_z_stat": z_stat,
    "ab_p_value": float(2.0 * norm.sf(abs(z_stat))),
    "ab_accept_pct": 100.0 * float(posterior.attrs["acceptance_rate"]),
    "ab_lift_mean_pp": 100.0 * float(posterior["lift"].mean()),
    "ab_lift_sd_pp": 100.0 * float(posterior["lift"].std()),
    "ab_margin_mean": float(posterior["margin"].mean()),
    "ab_margin_sd": float(posterior["margin"].std()),
    "ab_ops_mean": float(posterior["ops_cost"].mean()),
    "ab_ops_sd": float(posterior["ops_cost"].std()),
}.items():
    glue(key, val, display=False)

# %% [markdown]
# A standard two-proportion $z$-test on the raw pilot lift of
# +{glue:text}`ab_raw_lift_pp:.2f` percentage points yields a $z$-statistic of
# {glue:text}`ab_z_stat:.2f` and a two-sided $p$-value of
# {glue:text}`ab_p_value:.4f`. A naive significance rule therefore clears the
# 0.05 threshold and recommends an immediate full launch. The Bayesian model
# paints a more measured picture. Across four chains with a post-warmup
# acceptance rate of {glue:text}`ab_accept_pct:.1f`%, the sceptical prior
# shrinks the posterior mean conversion lift to +{glue:text}`ab_lift_mean_pp:.2f`
# percentage points with standard deviation {glue:text}`ab_lift_sd_pp:.2f`
# percentage points. Net contribution margin averages
# £{glue:text}`ab_margin_mean:.2f` with standard deviation
# £{glue:text}`ab_margin_sd:.2f`, and quarterly post-launch operations cost
# averages £{glue:text}`ab_ops_mean:.2f`k with standard deviation
# £{glue:text}`ab_ops_sd:.2f`k.
#
# ## Framing the rollout decision
#
# Passing the posterior dataset into `wager.Belief.from_dataset` preserves the
# `("chain", "draw")` sampling structure so every downstream score carries
# chain-aware split-ESS and MCSE diagnostics following
# {cite:t}`ab-vehtari2021rank`. Draws exported from PyMC, NumPyro, Stan, or
# tabular pipelines ingest identically via `Belief.from_datatree`,
# `Belief.from_inferencedata`, or `Belief.from_dataframe`.
#
# Rather than treating deployment as all-or-nothing, the product team evaluates
# four discrete actions measured by net quarterly payoff in thousands of pounds
# over 130,000 checkout visitors. Selecting `keep_control` leaves the existing
# checkout untouched at zero payoff. Launching `web_canary` routes 30% of
# traffic from self-serve web signups through the new flow at £12k in fixed
# release cost and 15% of full operations cost. Expanding to `staged_60pct`
# covers 60% of web and mobile checkout traffic at £40k fixed cost and 50% of
# operations cost. Committing to `full_rollout` migrates all 100% of checkout
# volume, including legacy enterprise billing webhooks, at £84k fixed cost and
# 100% of operations cost.

# %%
QUARTERLY_VISITORS = 130_000.0

ACTION_SPECS: dict[str, tuple[float, float, float]] = {
    "keep_control": (0.0, 0.0, 0.0),
    "web_canary": (0.30, 12.0, 0.15),
    "staged_60pct": (0.60, 40.0, 0.50),
    "full_rollout": (1.00, 84.0, 1.00),
}


def quarterly_payoff(action: str, draws: xr.Dataset) -> xr.DataArray:
    exposure, fixed_cost_k, ops_share = ACTION_SPECS[action]
    if exposure == 0.0:
        return xr.zeros_like(draws["lift"])
    gross_margin_k = (
        exposure * QUARTERLY_VISITORS * draws["lift"] * draws["margin"] / 1_000.0
    )
    return gross_margin_k - fixed_cost_k - ops_share * draws["ops_cost"]


belief = wager.Belief.from_dataset(posterior)
rollout = wager.Decision(
    belief,
    actions=list(ACTION_SPECS.keys()),
    payoff=quarterly_payoff,
)

ev_result = rollout.solve(wager.ExpectedValue())
ev_result

# %% tags=["remove-input"]
ev_gap = float(-ev_result.table["diff"].sel(action="staged_60pct"))
ev_gap_se = float(ev_result.table["diff_se"].sel(action="staged_60pct"))

for key, val in {
    "ab_ev_full": float(ev_result.table["score"].sel(action="full_rollout")),
    "ab_ev_full_se": float(ev_result.table["mc_se"].sel(action="full_rollout")),
    "ab_ev_full_ess": float(ev_result.table["ess"].sel(action="full_rollout")),
    "ab_ev_full_pbest": 100.0
    * float(ev_result.table["prob_best"].sel(action="full_rollout")),
    "ab_ev_full_regret": float(
        ev_result.table["expected_regret"].sel(action="full_rollout")
    ),
    "ab_ev_gap_staged": ev_gap,
    "ab_ev_gap_staged_se": ev_gap_se,
    "ab_ev_gap_z": ev_gap / ev_gap_se,
}.items():
    glue(key, val, display=False)

# %% [markdown]
# Under risk-neutral `ExpectedValue()`, `full_rollout` maximises expected
# quarterly payoff at £{glue:text}`ab_ev_full:.2f`k ±
# £{glue:text}`ab_ev_full_se:.2f`k, supported by a split-chain ESS of
# {glue:text}`ab_ev_full_ess:.0f` out of 4,000 MCMC draws. Because every action
# is evaluated on the same posterior draws, the paired advantage over
# `staged_60pct` is resolved cleanly at £{glue:text}`ab_ev_gap_staged:.2f`k ±
# £{glue:text}`ab_ev_gap_staged_se:.2f`k, placing `full_rollout`
# {glue:text}`ab_ev_gap_z:.1f` Monte Carlo standard errors ahead. Yet even the
# risk-neutral winner is best in only {glue:text}`ab_ev_full_pbest:.1f`% of
# posterior states and carries an expected regret of
# £{glue:text}`ab_ev_full_regret:.2f`k, signalling substantial downside exposure
# that a $p$-value or posterior-mean lift alone conceals.
#
# ## Risk preferences and feasibility constraints
#
# Decision-makers rarely evaluate a revenue-critical checkout migration on
# expected value alone. Comparing `ExpectedValue()` side by side against the
# exponential certainty equivalent `CARA.from_risk_tolerance(tolerance=125.0)`
# of {cite:t}`ab-pratt1964risk`, a convex `MeanCVaR(alpha=0.05, risk_weight=0.35)`
# blend, and lower-tail `CVaR(alpha=0.05)` following
# {cite:t}`ab-rockafellar2000cvar` reveals how sensitive the rollout choice is
# to downside risk.

# %%
comparison = rollout.compare(
    [
        wager.ExpectedValue(),
        wager.CARA.from_risk_tolerance(tolerance=125.0),
        wager.MeanCVaR(alpha=0.05, risk_weight=0.35),
        wager.CVaR(alpha=0.05),
    ]
)
comparison

# %% tags=["remove-input"]
cara_best = str(comparison.winners["cara(0.008)"])
mcvar_best = str(comparison.winners["mean_cvar(0.05, w=0.35)"])

for key, val in {
    "ab_cara_best": cara_best,
    "ab_cara_score": float(
        comparison.table["score"].sel(criterion="cara(0.008)", action=cara_best)
    ),
    "ab_mcvar_best": mcvar_best,
    "ab_mcvar_score": float(
        comparison.table["score"].sel(
            criterion="mean_cvar(0.05, w=0.35)", action=mcvar_best
        )
    ),
    "ab_cvar_best": str(comparison.winners["cvar(0.05)"]),
    "ab_cvar_full_loss": -float(
        comparison.table["score"].sel(criterion="cvar(0.05)", action="full_rollout")
    ),
    "ab_cvar_canary_loss": -float(
        comparison.table["score"].sel(criterion="cvar(0.05)", action="web_canary")
    ),
}.items():
    glue(key, val, display=False)

# %% [markdown]
# Every criterion selects a different action as aversion to adverse outcomes
# intensifies. Risk-neutral `ExpectedValue()` picks `full_rollout`, moderate
# utility curvature under `CARA(0.008)` steps back to {glue:text}`ab_cara_best`
# with a certainty equivalent of £{glue:text}`ab_cara_score:.2f`k,
# `MeanCVaR(0.05, w=0.35)` steps further back to {glue:text}`ab_mcvar_best` at
# £{glue:text}`ab_mcvar_score:.2f`k, and pure `CVaR(0.05)` chooses
# {glue:text}`ab_cvar_best` to avoid a worst-5% tail loss averaging
# £{glue:text}`ab_cvar_full_loss:.1f`k under `full_rollout` and
# £{glue:text}`ab_cvar_canary_loss:.1f`k under `web_canary`.
#
# Even teams that prefer maximising expected payoff frequently enforce an
# explicit release constraint on downside probability. Suppose product
# leadership requires every shipped rollout to achieve at least an 85% posterior
# probability of breaking even over the quarter, expressed in `wager` as
# `Constraint(ThresholdProbability(threshold=0.0), lower=0.85)`. Passing that
# constraint to `Decision.solve` excludes infeasible actions while reporting
# their full diagnostics alongside the feasible winner.

# %%
breakeven_prob = rollout.solve(wager.ThresholdProbability(threshold=0.0))
breakeven_constraint = wager.Constraint(
    wager.ThresholdProbability(threshold=0.0),
    lower=0.85,
)
constrained_ev = rollout.solve(
    wager.ExpectedValue(),
    constraints=[breakeven_constraint],
)
constrained_ev

# %% tags=["remove-input"]
con_best = str(constrained_ev.best_action)

for key, val in {
    "ab_p_be_canary": 100.0
    * float(breakeven_prob.table["score"].sel(action="web_canary")),
    "ab_p_be_staged": 100.0
    * float(breakeven_prob.table["score"].sel(action="staged_60pct")),
    "ab_p_be_full": 100.0
    * float(breakeven_prob.table["score"].sel(action="full_rollout")),
    "ab_con_best": con_best,
    "ab_con_score": float(constrained_ev.best_score),
    "ab_con_se": float(constrained_ev.table["mc_se"].sel(action=con_best)),
    "ab_con_cost": float(constrained_ev.table["diff"].sel(action="full_rollout")),
}.items():
    glue(key, val, display=False)

# %% [markdown]
# Only `keep_control` at 100% and `web_canary` at
# {glue:text}`ab_p_be_canary:.1f`% clear the 85% break-even threshold, whereas
# `staged_60pct` reaches {glue:text}`ab_p_be_staged:.1f`% and `full_rollout`
# reaches {glue:text}`ab_p_be_full:.1f`%. Under the constraint, the risk-neutral
# choice shifts to {glue:text}`ab_con_best` with an expected quarterly payoff of
# £{glue:text}`ab_con_score:.2f`k ± £{glue:text}`ab_con_se:.2f`k. The `diff`
# column quantifies the price of that risk discipline directly: satisfying the
# 85% break-even bound forfeits £{glue:text}`ab_con_cost:.2f`k in expected
# payoff relative to unconstrained `full_rollout`.
#
# ## Value of information and experiment sizing
#
# When a decision sits close enough for risk preferences and constraints to
# overturn the recommended rollout, the natural follow-up question is whether
# the team should gather more data before committing. Following
# {cite:t}`ab-raiffa1961applied`, `Decision.evpi` establishes an upper bound on
# the value of resolving all remaining uncertainty before choosing an action,
# both under risk-neutral `ExpectedValue()` and under cash-invariant
# `MeanCVaR(alpha=0.05, risk_weight=0.35)`.

# %%
evpi_ev = rollout.evpi()
evpi_ev

# %%
evpi_risk = rollout.evpi(wager.MeanCVaR(alpha=0.05, risk_weight=0.35))
evpi_risk

# %% tags=["remove-input"]
for key, val in {
    "ab_evpi_ev": float(evpi_ev.value),
    "ab_evpi_ev_se": float(evpi_ev.mc_se),
    "ab_evpi_risk": float(evpi_risk.value),
    "ab_evpi_risk_se": float(evpi_risk.mc_se),
}.items():
    glue(key, val, display=False)

# %% [markdown]
# Eliminating all uncertainty before choosing a rollout level is worth
# £{glue:text}`ab_evpi_ev:.2f`k ± £{glue:text}`ab_evpi_ev_se:.2f`k to a
# risk-neutral team and £{glue:text}`ab_evpi_risk:.2f`k ±
# £{glue:text}`ab_evpi_risk_se:.2f`k under `MeanCVaR(0.05, w=0.35)`. The
# risk-aware buying price is higher because learning the true state of the world
# avoids the deep lower-tail losses that penalised aggressive launch actions.
#
# Before designing a follow-up measurement, we isolate which uncertain parameter
# drives that value using Expected Value of Partial Perfect Information, or
# EVPPI. Following {cite:t}`ab-strong2014estimating`, `Decision.evppi` fits a
# penalised B-spline smoother across MCMC chains via cross-fitting so
# uninformative parameters remain unbiased near zero.

# %%
evppi_conversion = rollout.evppi(["p_control", "p_variant"])
evppi_conversion

# %%
evppi_margin = rollout.evppi("margin")
evppi_ops = rollout.evppi("ops_cost")
evppi_margin

# %% tags=["remove-input"]
for key, val in {
    "ab_evppi_conv": float(evppi_conversion.value),
    "ab_evppi_conv_se": float(evppi_conversion.mc_se),
    "ab_evppi_conv_share": 100.0 * float(evppi_conversion.value) / float(evpi_ev.value),
    "ab_evppi_margin_str": _fmt_gbp_k(float(evppi_margin.value)),
    "ab_evppi_margin_se": float(evppi_margin.mc_se),
    "ab_evppi_ops_str": _fmt_gbp_k(float(evppi_ops.value)),
    "ab_evppi_ops_se": float(evppi_ops.mc_se),
}.items():
    glue(key, val, display=False)

# %% [markdown]
# Resolving uncertainty in `p_control` and `p_variant` alone is worth
# £{glue:text}`ab_evppi_conv:.2f`k ± £{glue:text}`ab_evppi_conv_se:.2f`k,
# capturing {glue:text}`ab_evppi_conv_share:.1f`% of total EVPI. By contrast,
# resolving `margin` yields {glue:text}`ab_evppi_margin_str` ±
# £{glue:text}`ab_evppi_margin_se:.2f`k and resolving `ops_cost` yields
# {glue:text}`ab_evppi_ops_str` ± £{glue:text}`ab_evppi_ops_se:.2f`k.
# Commissioning a finance margin study or an engineering cost audit would not
# shift the rollout action; all decision-relevant uncertainty sits in the
# conversion rates.
#
# Extending the A/B test delivers finite binomial counts rather than perfect
# knowledge. Using regression-based Expected Value of Sample Information, or
# EVSI, following {cite:t}`ab-strong2015estimating`, we simulate additional
# 50/50 checkout traffic at 5,000 visitors per group per week conditional on
# each posterior draw. Holding the experiment open costs £4.5k per week in
# delayed rollout payoff and engineering maintenance, matching the profit-based
# experiment-sizing trade-off analysed by {cite:t}`ab-feit2019test`. Passing
# `cost=` to `Decision.evsi` reports Expected Net Benefit of Sampling, or ENBS,
# defined as $\text{EVSI} - \text{cost}$, for one-week, two-week, and four-week
# extensions.

# %%
WEEKLY_COST_K = 4.5


def make_ab_extension(n_per_group: int):
    def simulate_extension(ds: xr.Dataset, gen: np.random.Generator) -> xr.Dataset:
        kc_new = gen.binomial(n_per_group, ds["p_control"].values)
        kv_new = gen.binomial(n_per_group, ds["p_variant"].values)
        rate_c = kc_new / n_per_group
        rate_v = kv_new / n_per_group
        return xr.Dataset(
            {
                "rate_diff": (("chain", "draw"), rate_v - rate_c),
                "rate_c": (("chain", "draw"), rate_c),
            }
        )

    return simulate_extension


ext_1w = rollout.evsi(
    simulate=make_ab_extension(n_per_group=5_000), seed=42, cost=1 * WEEKLY_COST_K
)
ext_1w

# %%
ext_2w = rollout.evsi(
    simulate=make_ab_extension(n_per_group=10_000), seed=42, cost=2 * WEEKLY_COST_K
)
ext_2w

# %%
ext_4w = rollout.evsi(
    simulate=make_ab_extension(n_per_group=20_000), seed=42, cost=4 * WEEKLY_COST_K
)
ext_4w

# %% tags=["remove-input"]
for key, val in {
    "ab_evsi_1w": float(ext_1w.value),
    "ab_evsi_1w_se": float(ext_1w.mc_se),
    "ab_enbs_1w_str": _fmt_gbp_k(float(ext_1w.net_benefit or 0.0)),
    "ab_evsi_2w": float(ext_2w.value),
    "ab_evsi_2w_se": float(ext_2w.mc_se),
    "ab_enbs_2w_str": _fmt_gbp_k(float(ext_2w.net_benefit or 0.0)),
    "ab_evsi_4w": float(ext_4w.value),
    "ab_evsi_4w_se": float(ext_4w.mc_se),
    "ab_enbs_4w_str": _fmt_gbp_k(float(ext_4w.net_benefit or 0.0)),
}.items():
    glue(key, val, display=False)

# %% [markdown]
# Extending the pilot by one week of 5,000 additional visitors per group yields
# an EVSI of £{glue:text}`ab_evsi_1w:.2f`k ± £{glue:text}`ab_evsi_1w_se:.2f`k
# against a £4.5k cost, leaving a positive ENBS of {glue:text}`ab_enbs_1w_str`.
# Doubling the extension to two weeks raises EVSI to
# £{glue:text}`ab_evsi_2w:.2f`k ± £{glue:text}`ab_evsi_2w_se:.2f`k, yet the extra
# £4.5k holding cost pulls ENBS down to {glue:text}`ab_enbs_2w_str`. Running for
# four weeks reaches an EVSI of £{glue:text}`ab_evsi_4w:.2f`k ±
# £{glue:text}`ab_evsi_4w_se:.2f`k against £18.0k in cost, driving ENBS negative
# at {glue:text}`ab_enbs_4w_str`. Rather than rushing into `full_rollout` on a
# borderline $p$-value or over-testing for a month, the economic optimum is a
# single additional week of data collection followed by a fresh rollout decision
# once the updated posterior arrives.
#
# ## References
#
# ```{bibliography}
# :keyprefix: ab-
# :filter: docname in docnames
# ```
