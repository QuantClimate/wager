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
# # Parametric Frost Protection and Weather Insurance
#
# Perennial fruit growers face acute, asymmetric weather risk during the
# late-spring blossom window. Most seasons pass with little freezing damage, yet
# a single clear radiative-frost night after budburst can destroy most of a
# harvest and threaten farm solvency. Choosing between carrying the risk,
# purchasing a parametric weather-index contract, leasing active frost-protection
# equipment, or combining both depends jointly on climate uncertainty, local
# basis risk, risk aversion, and lender solvency covenants.
#
# This case study builds a complete Bayesian decision analysis for a 40-hectare
# commercial apple orchard in Central England. We first fit a Bayesian
# Student-$t$ trend model to 45 observed seasons of daily minimum temperature
# records from the UK Met Office Hadley Centre Central England Temperature
# series, known as HadCET and documented by
# {cite:t}`weather-parker2005uncertainties`. We then pass the resulting
# four-chain Markov chain Monte Carlo posterior-predictive draws into `wager` to
# compare four protection actions under risk-neutral and risk-averse criteria,
# impose a break-even solvency constraint, and value pre-season frost forecasts
# using EVPI, EVPPI, EVSI, and ENBS.

# %%
import os
from pathlib import Path

import numpy as np
import xarray as xr
from myst_nb import glue
from scipy import optimize, stats

import wager

# %% [markdown]
# ## Observed climate record and Bayesian frost model
#
# During full bloom from mid-April through May, apple blossoms suffer incipient
# injury near $-1.5\,^\circ\text{C}$ and widespread bud kill below
# $-3.0\,^\circ\text{C}$, as documented by {cite:t}`weather-snyder2005frost`.
# The vector below records the observed seasonal minimum daily temperature in
# degrees Celsius between 15 April and 31 May for each year from 1981 to 2025,
# extracted from the official HadCET daily minimum series
# `mintemp_daily_totals.txt`. Across those 45 complete seasons, late-spring
# minima range from $-2.2\,^\circ\text{C}$ in 1997 and $-2.1\,^\circ\text{C}$ in
# 1995 up to $+3.8\,^\circ\text{C}$ in 2006 and 2007, with 21 seasons dropping
# below freezing.
#
# To forecast the 2026 blossom window while accounting for both gradual spring
# warming and occasional severe cold outbreaks, we model each seasonal minimum
# $y_t$ with a Student-$t$ linear trend over decades centred at 2003,
# $x_t = (\text{year}_t - 2003) / 10$,
#
# $$
# y_t \sim \text{Student-}t\bigl(\nu,\; \alpha + \beta x_t,\; \sigma\bigr).
# $$
#
# Weakly informative priors place $\alpha \sim \mathcal{N}(0, 3^2)$,
# $\beta \sim \mathcal{N}(0, 1^2)$, $\sigma \sim \text{HalfNormal}(2)$, and
# $\nu - 2 \sim \text{Gamma}(2, 6)$, ensuring finite variance while permitting
# heavy cold tails. Inference runs four independent random-walk
# Metropolis-Hastings chains preconditioned with the inverse Hessian at the
# maximum a posteriori estimate, retaining 1,000 thinned draws per chain after
# 1,000 warmup steps.
#
# For each posterior draw, we simulate three season-level quantities for 2026.
# First, `station_temp` is drawn from the posterior-predictive Student-$t$
# distribution at $x_{2026} = 2.3$, representing the regional HadCET index used
# to settle a parametric weather contract. Second, `basis_error` follows
# $\mathcal{N}(-0.6, 0.70^2)\,^\circ\text{C}$ to reflect nocturnal cold-air
# pooling in the valley-floor orchard relative to the regional screen-height
# index, introducing genuine basis risk of the kind analysed by
# {cite:t}`weather-clarke2016theory`. Third, `harvest_value` follows
# $\text{LogNormal}(\log 320, 0.12^2)$ in thousands of pounds, capturing
# frost-free yield and wholesale apple price uncertainty across the 40-hectare
# orchard. The posterior dataset is cached to disk so documentation builds remain
# fast and reproducible; setting `WAGER_REFIT=1` re-runs the full sampler.

# %%
# Verified UK Met Office HadCET seasonal minimum daily temperatures (°C),
# 15 April to 31 May, 1981-2025 (Parker and Horton, 2005), grouped by decade.
OBS_YEARS = np.arange(1981, 2026, dtype=np.float64)
OBS_MIN_TEMP = np.fromstring(
    """
    -0.9 -0.6  0.5  0.1 -1.9  2.1  1.3 -1.2 -1.2  1.3
    -1.2  1.7  1.7  0.7 -2.1 -0.4 -2.2  0.1 -2.0 -1.1
    -0.1  0.0  2.0  1.8 -0.4  3.8  3.8 -0.5  3.0 -0.2
     1.4 -1.4  0.9  0.6  0.2 -1.1 -0.4  1.6  1.5 -0.7
    -1.3  0.9 -0.7  0.7  2.4
    """,
    sep=" ",
)

CACHE_PATH = (
    Path("docs/tutorials/data/weather_insurance_posterior.nc")
    if Path("docs/tutorials").is_dir()
    else Path("data/weather_insurance_posterior.nc")
)


def fit_frost_model(
    years: np.ndarray,
    temps: np.ndarray,
    *,
    target_year: float = 2026.0,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 2,
    seed: int = 2026,
) -> xr.Dataset:
    x_dec = (years - 2003.0) / 10.0
    x_next = (target_year - 2003.0) / 10.0

    def log_posterior(theta: np.ndarray) -> float:
        alpha, beta, log_sigma, log_nu_m2 = theta
        sigma = np.exp(log_sigma)
        nu_m2 = np.exp(log_nu_m2)
        if not (1e-4 < sigma < 100.0 and 1e-3 < nu_m2 < 500.0):
            return -np.inf
        nu = nu_m2 + 2.0
        mu = alpha + beta * x_dec
        ll = np.sum(stats.t.logpdf(temps, df=nu, loc=mu, scale=sigma))
        lp = (
            stats.norm.logpdf(alpha, 0.0, 3.0)
            + stats.norm.logpdf(beta, 0.0, 1.0)
            + stats.halfnorm.logpdf(sigma, scale=2.0)
            + log_sigma
            + stats.gamma.logpdf(nu_m2, a=2.0, scale=6.0)
            + log_nu_m2
        )
        return float(ll + lp)

    init = np.array([0.3, 0.2, 0.4, 2.0], dtype=np.float64)
    map_res = optimize.minimize(lambda th: -log_posterior(th), init, method="BFGS")
    map_th = map_res.x

    eps = 1e-4
    dim = map_th.size
    hess = np.zeros((dim, dim), dtype=np.float64)
    f0 = -log_posterior(map_th)
    for i in range(dim):
        ei = np.zeros(dim, dtype=np.float64)
        ei[i] = eps
        hess[i, i] = (
            -log_posterior(map_th + ei) - 2.0 * f0 - log_posterior(map_th - ei)
        ) / eps**2
        for j in range(i + 1, dim):
            ej = np.zeros(dim, dtype=np.float64)
            ej[j] = eps
            hess[i, j] = hess[j, i] = (
                -log_posterior(map_th + ei + ej)
                + log_posterior(map_th + ei - ej)
                + log_posterior(map_th - ei + ej)
                - log_posterior(map_th - ei - ej)
            ) / (4.0 * eps**2)

    proposal_chol = np.linalg.cholesky((2.38**2 / dim) * np.linalg.inv(hess))
    rng = np.random.default_rng(seed)
    samples = np.empty((n_chains, n_draws, dim), dtype=np.float64)
    total_steps = n_warmup + n_draws * thin

    for chain in range(n_chains):
        cur = map_th + 0.5 * (proposal_chol @ rng.normal(size=dim))
        cur_lp = log_posterior(cur)
        for step in range(total_steps):
            prop = cur + proposal_chol @ rng.normal(size=dim)
            prop_lp = log_posterior(prop)
            if np.log(rng.random()) < prop_lp - cur_lp:
                cur, cur_lp = prop, prop_lp
            if step >= n_warmup and (step - n_warmup) % thin == 0:
                samples[chain, (step - n_warmup) // thin] = cur

    alpha = samples[:, :, 0]
    beta = samples[:, :, 1]
    sigma = np.exp(samples[:, :, 2])
    nu = np.exp(samples[:, :, 3]) + 2.0

    mu_next = alpha + beta * x_next
    station_temp = mu_next + sigma * rng.standard_t(df=nu)
    basis_error = rng.normal(-0.6, 0.70, size=(n_chains, n_draws))
    harvest_value = rng.lognormal(
        mean=np.log(320.0), sigma=0.12, size=(n_chains, n_draws)
    )

    return xr.Dataset(
        {
            "alpha": (("chain", "draw"), alpha),
            "beta": (("chain", "draw"), beta),
            "sigma": (("chain", "draw"), sigma),
            "nu": (("chain", "draw"), nu),
            "station_temp": (("chain", "draw"), station_temp),
            "basis_error": (("chain", "draw"), basis_error),
            "harvest_value": (("chain", "draw"), harvest_value),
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
    posterior = fit_frost_model(OBS_YEARS, OBS_MIN_TEMP)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    posterior.to_netcdf(CACHE_PATH, engine="scipy")

# %% tags=["remove-input"]
beta_mean = float(posterior["beta"].mean())
beta_sd = float(posterior["beta"].std())
sigma_mean = float(posterior["sigma"].mean())
nu_median = float(posterior["nu"].median())
station_mean = float(posterior["station_temp"].mean())
station_q05 = float(posterior["station_temp"].quantile(0.05))
orchard_draws = posterior["station_temp"] + posterior["basis_error"]
orchard_q05 = float(orchard_draws.quantile(0.05))
p_frost_15 = 100.0 * float((orchard_draws < -1.5).mean())
p_frost_25 = 100.0 * float((orchard_draws < -2.5).mean())

glue("weather_beta_mean", beta_mean, display=False)
glue("weather_beta_sd", beta_sd, display=False)
glue("weather_sigma_mean", sigma_mean, display=False)
glue("weather_nu_median", nu_median, display=False)
glue("weather_station_mean", station_mean, display=False)
glue("weather_station_q05", station_q05, display=False)
glue("weather_orchard_q05", orchard_q05, display=False)
glue("weather_p_frost_15", p_frost_15, display=False)
glue("weather_p_frost_25", p_frost_25, display=False)

# %% [markdown]
# The fitted climate posterior estimates a modest warming trend of
# +{glue:text}`weather_beta_mean:.2f` ± {glue:text}`weather_beta_sd:.2f` °C per
# decade alongside an interannual scale of {glue:text}`weather_sigma_mean:.2f` °C
# and median Student-$t$ degrees of freedom {glue:text}`weather_nu_median:.1f`.
# Even with warming, interannual variability dominates the 2026 outlook: the
# regional HadCET predictive mean sits at {glue:text}`weather_station_mean:.2f` °C
# with a 5th percentile of {glue:text}`weather_station_q05:.2f` °C. Once valley
# cold-air pooling is added, the orchard's 5th percentile drops to
# {glue:text}`weather_orchard_q05:.2f` °C, leaving a
# {glue:text}`weather_p_frost_15:.1f`% chance of dropping below $-1.5\,^\circ\text{C}$
# and a {glue:text}`weather_p_frost_25:.1f`% chance of a severe freeze below
# $-2.5\,^\circ\text{C}$.
#
# ## Orchard economics and candidate actions
#
# Passing `posterior` to `wager.Belief.from_dataset` wraps the four-chain draws
# into an immutable belief that preserves `("chain", "draw")` structure for
# split-chain effective sample size and Monte Carlo standard error diagnostics
# following {cite:t}`weather-vehtari2021rank`. Draws produced externally by
# PyMC, NumPyro, Stan, or ensemble weather forecast systems can be ingested
# identically through `wager.Belief.from_datatree` or
# `wager.Belief.from_inferencedata`.
#
# Crop loss follows a logistic blossom-kill curve calibrated to the critical
# apple-blossom damage temperatures reported by
# {cite:t}`weather-snyder2005frost`, reaching 10% damage near $-1.5\,^\circ\text{C}$,
# 50% at $-2.4\,^\circ\text{C}$, and 90% near $-3.3\,^\circ\text{C}$. Fixed
# pre-harvest operating expenses and seasonal loan repayments total £190k, so
# net seasonal farm profit in thousands of pounds equals surviving harvest
# revenue plus any insurance payout minus protection outlays and fixed
# obligations.
#
# Before budburst, the grower must commit to one of four discrete actions.
# Remaining `uninsured` avoids upfront outlays and maximises profit in mild
# springs, yet leaves the farm fully exposed to a deep radiative frost. Buying
# `parametric_cover` pays a £23.5k commercial premium for an index contract
# settling on `station_temp`: whenever the regional index falls below a strike
# of $-0.5\,^\circ\text{C}$, the contract pays £80k per degree up to a £240k
# cap, corresponding to roughly a 25% commercial loading above actuarial
# expectation. Leasing `frost_fans` costs £36.0k for wind machines and standby
# fuel that raise effective orchard temperature by $2.0\,^\circ\text{C}$ directly
# on site, eliminating basis risk. Finally, `fans_plus_cover` pairs the wind
# machines with a catastrophic parametric layer costing £8.2k that pays £75k per
# degree below $-1.5\,^\circ\text{C}$ up to a £180k cap to buffer extreme cold
# snaps.

# %%
FIXED_COST = 190.0
PARAMETRIC_PREMIUM = 23.5
FAN_COST = 36.0
CAT_PREMIUM = 8.2


def blossom_damage(temp: xr.DataArray) -> xr.DataArray:
    return 1.0 / (1.0 + np.exp(2.4 * (temp + 2.4)))


def index_payout(
    station_temp: xr.DataArray,
    *,
    strike: float,
    tick: float,
    cap: float,
) -> xr.DataArray:
    return np.minimum(cap, tick * np.maximum(0.0, strike - station_temp))


def seasonal_profit(action: str, draws: xr.Dataset) -> xr.DataArray:
    orchard_temp = draws["station_temp"] + draws["basis_error"]
    revenue = draws["harvest_value"]

    if action == "uninsured":
        return revenue * (1.0 - blossom_damage(orchard_temp)) - FIXED_COST
    if action == "parametric_cover":
        payout = index_payout(draws["station_temp"], strike=-0.5, tick=80.0, cap=240.0)
        return (
            revenue * (1.0 - blossom_damage(orchard_temp))
            + payout
            - PARAMETRIC_PREMIUM
            - FIXED_COST
        )
    if action == "frost_fans":
        return (
            revenue * (1.0 - blossom_damage(orchard_temp + 2.0)) - FAN_COST - FIXED_COST
        )
    if action == "fans_plus_cover":
        payout = index_payout(draws["station_temp"], strike=-1.5, tick=75.0, cap=180.0)
        return (
            revenue * (1.0 - blossom_damage(orchard_temp + 2.0))
            + payout
            - FAN_COST
            - CAT_PREMIUM
            - FIXED_COST
        )
    raise ValueError(f"Unknown action: {action!r}")


belief = wager.Belief.from_dataset(posterior)
frost_decision = wager.Decision(
    belief,
    actions=["uninsured", "parametric_cover", "frost_fans", "fans_plus_cover"],
    payoff=seasonal_profit,
)

ev_result = frost_decision.solve(wager.ExpectedValue())
ev_result

# %% tags=["remove-input"]
ev_best = str(ev_result.best_action)
ev_best_score = float(ev_result.best_score)
ev_best_se = float(ev_result.table["mc_se"].sel(action=ev_best))
ev_param_diff = float(-ev_result.table["diff"].sel(action="parametric_cover"))
ev_param_diff_se = float(ev_result.table["diff_se"].sel(action="parametric_cover"))

glue("weather_ev_best", ev_best, display=False)
glue("weather_ev_best_score", ev_best_score, display=False)
glue("weather_ev_best_se", ev_best_se, display=False)
glue("weather_ev_param_diff", ev_param_diff, display=False)
glue("weather_ev_param_diff_se", ev_param_diff_se, display=False)

# %% [markdown]
# Under risk-neutral expected profit, remaining {glue:text}`weather_ev_best`
# leads at £{glue:text}`weather_ev_best_score:.2f`k ±
# £{glue:text}`weather_ev_best_se:.2f`k, ahead of `parametric_cover` by
# £{glue:text}`weather_ev_param_diff:.2f`k ±
# £{glue:text}`weather_ev_param_diff_se:.2f`k. Because commercial index
# insurance carries a positive loading and wind machines must be leased before
# the frost arrives, every protective action reduces expected seasonal profit.
#
# ## Comparing risk preferences and the cost of basis risk
#
# A family-owned orchard rarely evaluates ruinous losses linearly. Calling
# `Decision.compare` evaluates all four candidate actions side by side across
# `ExpectedValue()`, the Constant Absolute Risk Aversion certainty equivalent
# `CARA.from_risk_tolerance(tolerance=250.0)` of {cite:t}`weather-pratt1964risk`,
# a balanced `MeanCVaR(alpha=0.05, risk_weight=0.5)` criterion, and pure
# lower-tail `CVaR(alpha=0.05)` following {cite:t}`weather-rockafellar2000cvar`.

# %%
risk_comparison = frost_decision.compare(
    [
        wager.ExpectedValue(),
        wager.CARA.from_risk_tolerance(tolerance=250.0),
        wager.MeanCVaR(alpha=0.05, risk_weight=0.5),
        wager.CVaR(alpha=0.05),
    ]
)
risk_comparison

# %% tags=["remove-input"]
cara_best = str(risk_comparison.winners["cara(0.004)"])
cara_best_score = float(
    risk_comparison.table["score"].sel(criterion="cara(0.004)", action=cara_best)
)
cara_unins_score = float(
    risk_comparison.table["score"].sel(criterion="cara(0.004)", action="uninsured")
)
mcvar_best = str(risk_comparison.winners["mean_cvar(0.05, w=0.5)"])
cvar_best = str(risk_comparison.winners["cvar(0.05)"])
cvar_unins = float(
    risk_comparison.table["score"].sel(criterion="cvar(0.05)", action="uninsured")
)
cvar_param = float(
    risk_comparison.table["score"].sel(
        criterion="cvar(0.05)", action="parametric_cover"
    )
)
cvar_fans = float(
    risk_comparison.table["score"].sel(criterion="cvar(0.05)", action="frost_fans")
)
cvar_hybrid = float(
    risk_comparison.table["score"].sel(criterion="cvar(0.05)", action="fans_plus_cover")
)

glue("weather_cara_best", cara_best, display=False)
glue("weather_cara_best_score", cara_best_score, display=False)
glue("weather_cara_unins_score", cara_unins_score, display=False)
glue("weather_mcvar_best", mcvar_best, display=False)
glue("weather_cvar_best", cvar_best, display=False)
glue("weather_cvar_unins_loss", abs(cvar_unins), display=False)
glue("weather_cvar_param_loss", abs(cvar_param), display=False)
glue("weather_cvar_fans_loss", abs(cvar_fans), display=False)
glue("weather_cvar_hybrid", cvar_hybrid, display=False)

# %% [markdown]
# Risk preferences partition the decision cleanly. Moderate risk aversion under
# `CARA(0.004)` shifts the choice from `uninsured` at a certainty equivalent of
# £{glue:text}`weather_cara_unins_score:.2f`k to {glue:text}`weather_cara_best`
# at £{glue:text}`weather_cara_best_score:.2f`k, because the parametric payout
# trims much of the moderate frost downside at lower cost than leasing wind
# machines. Once tail outcomes receive direct weight under
# `MeanCVaR(0.05, w=0.5)` or `CVaR(0.05)`, however, basis risk becomes decisive:
# in the worst 5% of seasons, valley cold pooling leaves `parametric_cover` with
# an average loss of £{glue:text}`weather_cvar_param_loss:.2f`k compared with
# £{glue:text}`weather_cvar_unins_loss:.2f`k uninsured and
# £{glue:text}`weather_cvar_fans_loss:.2f`k under `frost_fans`. Combining on-site
# warming with catastrophic cover under {glue:text}`weather_cvar_best` lifts
# the worst 5% tail into positive territory at
# +£{glue:text}`weather_cvar_hybrid:.2f`k, echoing the finding of
# {cite:t}`weather-clarke2016theory` that strong downside aversion penalises
# standalone index insurance when basis risk is present.
#
# ## Enforcing a farm solvency constraint
#
# Even an expected-profit maximiser rarely operates without lender covenants.
# Suppose the grower's seasonal credit facility requires at least a 95%
# posterior probability of covering all £190k of fixed operating and debt-service
# obligations, meaning net seasonal profit must remain non-negative with
# probability at least 0.95. Passing a `wager.Constraint` on
# `wager.ThresholdProbability(threshold=0.0)` into `Decision.solve` evaluates
# every action's solvency probability and restricts selection to feasible
# choices.

# %%
solvency_probs = frost_decision.solve(wager.ThresholdProbability(threshold=0.0))
solvency_probs

# %%
solvency_covenant = wager.Constraint(
    wager.ThresholdProbability(threshold=0.0),
    lower=0.95,
)
constrained_ev = frost_decision.solve(
    wager.ExpectedValue(),
    constraints=[solvency_covenant],
)
constrained_ev

# %% tags=["remove-input"]
p_solv_unins = 100.0 * float(solvency_probs.table["score"].sel(action="uninsured"))
p_solv_param = 100.0 * float(
    solvency_probs.table["score"].sel(action="parametric_cover")
)
p_solv_fans = 100.0 * float(solvency_probs.table["score"].sel(action="frost_fans"))
p_solv_hybrid = 100.0 * float(
    solvency_probs.table["score"].sel(action="fans_plus_cover")
)
const_best = str(constrained_ev.best_action)
const_best_score = float(constrained_ev.best_score)
const_best_se = float(constrained_ev.table["mc_se"].sel(action=const_best))
const_gap_hybrid = float(-constrained_ev.table["diff"].sel(action="fans_plus_cover"))
const_gap_hybrid_se = float(
    constrained_ev.table["diff_se"].sel(action="fans_plus_cover")
)

glue("weather_p_solv_unins", p_solv_unins, display=False)
glue("weather_p_solv_param", p_solv_param, display=False)
glue("weather_p_solv_fans", p_solv_fans, display=False)
glue("weather_p_solv_hybrid", p_solv_hybrid, display=False)
glue("weather_const_best", const_best, display=False)
glue("weather_const_best_score", const_best_score, display=False)
glue("weather_const_best_se", const_best_se, display=False)
glue("weather_const_gap_hybrid", const_gap_hybrid, display=False)
glue("weather_const_gap_hybrid_se", const_gap_hybrid_se, display=False)

# %% [markdown]
# Solvency probabilities reveal the operational consequence of basis risk.
# Remaining `uninsured` breaks even in only {glue:text}`weather_p_solv_unins:.1f`%
# of draws, and `parametric_cover` reaches {glue:text}`weather_p_solv_param:.1f`%,
# falling short of the 95% covenant because severe local frosts can still occur
# when the regional index triggers an inadequate payout. Both `frost_fans` at
# {glue:text}`weather_p_solv_fans:.1f`% and `fans_plus_cover` at
# {glue:text}`weather_p_solv_hybrid:.1f`% satisfy the covenant. Among feasible
# choices, {glue:text}`weather_const_best` maximises expected profit at
# £{glue:text}`weather_const_best_score:.2f`k ±
# £{glue:text}`weather_const_best_se:.2f`k, outperforming `fans_plus_cover` by
# £{glue:text}`weather_const_gap_hybrid:.2f`k ±
# £{glue:text}`weather_const_gap_hybrid_se:.2f`k. Every one of the four actions
# therefore wins under a distinct, economically coherent decision rule.
#
# ## Value of Information for seasonal frost forecasts
#
# Rather than committing blindly in early spring, the grower can purchase
# seasonal meteorological intelligence before deciding whether to stay
# uninsured, buy parametric cover, or lease wind machines. Value of Information
# analysis, introduced by {cite:t}`weather-raiffa1961applied`, places a direct
# monetary bound on what such forecasts are worth.
#
# ### Risk-neutral and risk-aware EVPI
#
# Calling `Decision.evpi` without arguments computes the Expected Value of
# Perfect Information under `ExpectedValue()`. Passing any cash-invariant
# criterion such as `CARA` or `MeanCVaR` computes the exact buying price of
# perfect foresight under that risk preference.

# %%
evpi_neutral = frost_decision.evpi()
evpi_neutral

# %%
evpi_cara = frost_decision.evpi(wager.CARA.from_risk_tolerance(tolerance=250.0))
evpi_cara

# %%
evpi_mcvar = frost_decision.evpi(wager.MeanCVaR(alpha=0.05, risk_weight=0.5))
evpi_mcvar

# %% tags=["remove-input"]
glue("weather_evpi_ev", float(evpi_neutral.value), display=False)
glue("weather_evpi_ev_se", float(evpi_neutral.mc_se), display=False)
glue("weather_evpi_cara", float(evpi_cara.value), display=False)
glue("weather_evpi_cara_se", float(evpi_cara.mc_se), display=False)
glue("weather_evpi_mcvar", float(evpi_mcvar.value), display=False)
glue("weather_evpi_mcvar_se", float(evpi_mcvar.mc_se), display=False)

# %% [markdown]
# To a risk-neutral grower, knowing the upcoming season's exact frost and market
# realisation before acting is worth £{glue:text}`weather_evpi_ev:.2f`k ±
# £{glue:text}`weather_evpi_ev_se:.2f`k, because foresight lets the orchard stay
# uninsured in mild springs while activating wind machines or cover only in
# freezing years. Risk aversion raises willingness to pay for climate foresight
# still further: risk-aware EVPI rises to
# £{glue:text}`weather_evpi_cara:.2f`k ± £{glue:text}`weather_evpi_cara_se:.2f`k
# under `CARA(0.004)` and £{glue:text}`weather_evpi_mcvar:.2f`k ±
# £{glue:text}`weather_evpi_mcvar_se:.2f`k under `MeanCVaR(0.05, w=0.5)`,
# reflecting the extra value of avoiding worst-case frost losses without paying
# for protection in benign years.
#
# ### Which uncertainty drives the choice: cross-fitted EVPPI
#
# Perfect knowledge of every variable is unattainable, so the grower needs to
# know whether to spend monitoring budgets on regional climate forecasts,
# on-site microclimate sensors, or apple market intelligence. Expected Value of
# Partial Perfect Information, or EVPPI, isolates the expected gain from
# resolving one belief variable at a time via the penalised B-spline smoother
# and chain-aware cross-fitting of {cite:t}`weather-strong2014estimating`.

# %%
evppi_station = frost_decision.evppi("station_temp")
evppi_station

# %%
evppi_basis = frost_decision.evppi("basis_error")
evppi_basis

# %%
evppi_harvest = frost_decision.evppi("harvest_value")
evppi_harvest

# %% tags=["remove-input"]
evppi_st_val = float(evppi_station.value)
evppi_st_pct = 100.0 * evppi_st_val / float(evpi_neutral.value)
evppi_harv_val = float(evppi_harvest.value)
evppi_harv_str = (
    f"-£{abs(evppi_harv_val):.2f}k" if evppi_harv_val < 0 else f"£{evppi_harv_val:.2f}k"
)

glue("weather_evppi_st", evppi_st_val, display=False)
glue("weather_evppi_st_se", float(evppi_station.mc_se), display=False)
glue("weather_evppi_st_pct", evppi_st_pct, display=False)
glue("weather_evppi_basis", float(evppi_basis.value), display=False)
glue("weather_evppi_basis_se", float(evppi_basis.mc_se), display=False)
glue("weather_evppi_harv_str", evppi_harv_str, display=False)
glue("weather_evppi_harv_se", float(evppi_harvest.mc_se), display=False)

# %% [markdown]
# Regional late-spring temperature `station_temp` accounts for
# {glue:text}`weather_evppi_st_pct:.1f`% of total EVPI at
# £{glue:text}`weather_evppi_st:.2f`k ± £{glue:text}`weather_evppi_st_se:.2f`k.
# Resolving the site microclimate anomaly `basis_error` alone yields a smaller
# but genuine gain of £{glue:text}`weather_evppi_basis:.2f`k ±
# £{glue:text}`weather_evppi_basis_se:.2f`k, because knowing whether cold air
# pools heavily in the orchard helps distinguish when wind machines beat index
# cover. By contrast, `harvest_value` produces an unclamped cross-fitted
# estimate of {glue:text}`weather_evppi_harv_str` ±
# £{glue:text}`weather_evppi_harv_se:.2f`k, confirming that wholesale apple price
# uncertainty does not change the optimal frost action.
#
# ### Valuing forecast products: EVSI and ENBS
#
# Real meteorological services deliver noisy forecasts rather than perfect
# foresight. Regression-based Expected Value of Sample Information, or EVSI,
# introduced by {cite:t}`weather-strong2015estimating`, evaluates the expected
# gain from conditioning the grower's policy on simulated forecast summaries,
# while the Expected Net Benefit of Sampling, or ENBS, subtracts the forecast
# fee directly in thousands of pounds.
#
# We compare two concrete pre-season purchases. The first is a £4.0k commercial
# sub-seasonal frost outlook predicting `station_temp` with forecast error
# standard deviation $0.85\,^\circ\text{C}$. The second is a £28.0k bespoke
# dynamical downscaling and orchard microclimate instrumentation package
# predicting `station_temp` to $0.35\,^\circ\text{C}$ and `basis_error` to
# $0.45\,^\circ\text{C}$.


# %%
def subseasonal_outlook(ds: xr.Dataset, gen: np.random.Generator) -> np.ndarray:
    return gen.normal(ds["station_temp"].values, 0.85)


def bespoke_forecast_package(ds: xr.Dataset, gen: np.random.Generator) -> xr.Dataset:
    return xr.Dataset(
        {
            "forecast_station": (
                ("chain", "draw"),
                gen.normal(ds["station_temp"].values, 0.35),
            ),
            "forecast_basis": (
                ("chain", "draw"),
                gen.normal(ds["basis_error"].values, 0.45),
            ),
        }
    )


outlook_evsi = frost_decision.evsi(
    simulate=subseasonal_outlook,
    seed=42,
    cost=4.0,
)
outlook_evsi

# %%
bespoke_evsi = frost_decision.evsi(
    simulate=bespoke_forecast_package,
    seed=42,
    cost=28.0,
)
bespoke_evsi

# %% tags=["remove-input"]
enbs_besp_val = float(bespoke_evsi.net_benefit or 0.0)
enbs_besp_str = (
    f"-£{abs(enbs_besp_val):.2f}k" if enbs_besp_val < 0 else f"£{enbs_besp_val:.2f}k"
)

glue("weather_evsi_out", float(outlook_evsi.value), display=False)
glue("weather_evsi_out_se", float(outlook_evsi.mc_se), display=False)
glue("weather_enbs_out", float(outlook_evsi.net_benefit or 0.0), display=False)
glue("weather_evsi_besp", float(bespoke_evsi.value), display=False)
glue("weather_evsi_besp_se", float(bespoke_evsi.mc_se), display=False)
glue("weather_enbs_besp_str", enbs_besp_str, display=False)

# %% [markdown]
# The £4.0k sub-seasonal frost outlook delivers an EVSI of
# £{glue:text}`weather_evsi_out:.2f`k ± £{glue:text}`weather_evsi_out_se:.2f`k
# and a strongly positive ENBS of +£{glue:text}`weather_enbs_out:.2f`k, easily
# justifying its subscription fee before the blossom window opens. Commissioning
# the £28.0k bespoke dynamical and microclimate package raises EVSI to
# £{glue:text}`weather_evsi_besp:.2f`k ± £{glue:text}`weather_evsi_besp_se:.2f`k,
# capturing most of the available perfect-information gain, yet yields a negative
# ENBS of {glue:text}`weather_enbs_besp_str` because its extra accuracy costs
# far more than the marginal improvement in seasonal decision quality.
#
# ## References
#
# ```{bibliography}
# :keyprefix: weather-
# :filter: docname in docnames
# ```
