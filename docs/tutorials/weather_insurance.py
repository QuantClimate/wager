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
# commercial apple orchard in Central England. We fit a Bayesian Student-$t$
# trend model to 45 observed seasons of daily minimum temperature records from
# the UK Met Office Hadley Centre Central England Temperature series, known as
# HadCET and documented by {cite:t}`weather-parker2005uncertainties`. We then
# pass the resulting four-chain Markov chain Monte Carlo posterior-predictive
# draws into `wager` to compare four protection actions under risk-neutral and
# risk-averse criteria, impose a break-even solvency constraint, and value
# pre-season frost forecasts using EVPI, EVPPI, EVSI, and ENBS.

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
# Across the mid-April to May full-bloom and post-bloom fruit-set window,
# controlled-chamber critical temperatures for apple blossoms begin near
# $-2.2\,^\circ\text{C}$, while post-bloom fruitlets and field safety margins
# for radiative frost raise practical injury thresholds closer to
# $-1.5\,^\circ\text{C}$, as documented by {cite:t}`weather-snyder2005frost`.
# The record below gives the observed seasonal minimum daily temperature in
# degrees Celsius between 15 April and 31 May for each year from 1981 to 2025,
# extracted from the official HadCET daily minimum series
# `mintemp_daily_totals.txt`. Across those 45 complete seasons, late-spring
# minima range from $-2.2\,^\circ\text{C}$ in 1997 and $-2.1\,^\circ\text{C}$ in
# 1995 up to $+3.8\,^\circ\text{C}$ in 2006 and 2007, with 21 seasons dropping
# below freezing.
#
# To forecast the 2026 blossom window while accounting for gradual warming and
# severe cold outbreaks, we model each seasonal minimum $y_t$ with a Student-$t$
# linear trend over decades centred at 2003, $x_t = (\text{year}_t - 2003) / 10$,
#
# $$
# y_t \sim \text{Student-}t\bigl(\nu,\; \alpha + \beta x_t,\; \sigma\bigr).
# $$
#
# Weakly informative priors place $\alpha \sim \mathcal{N}(0, 3^2)$,
# $\beta \sim \mathcal{N}(0, 1^2)$, $\sigma \sim \text{HalfNormal}(2)$, and a
# Gamma prior on $\nu - 2$ with shape $2$ and scale $6$, equivalently rate
# $1/6$, ensuring finite variance while permitting heavy cold tails. Inference
# runs four random-walk Metropolis-Hastings chains initialised near the maximum
# a posteriori estimate. Each chain adapts its proposal covariance during 2,000
# warmup steps, then fixes that covariance for 5,000 post-warmup transitions
# thinned by 5 to retain 1,000 draws per chain.
#
# Conditional on each posterior draw, we simulate three season-level quantities
# for 2026: `station_temp` from the posterior-predictive Student-$t$
# distribution at $x_{2026} = 2.3$ for the regional HadCET index; `basis_error`
# from $\mathcal{N}(-0.6, 0.70^2)\,^\circ\text{C}$ for nocturnal cold-air
# pooling in the valley-floor orchard, introducing basis risk of the kind
# analysed by {cite:t}`weather-clarke2016theory`; and `harvest_value` from
# $\text{LogNormal}(\log 320, 0.12^2)$ in thousands of pounds for frost-free
# orchard revenue. The posterior dataset is cached to disk so documentation
# builds stay fast and reproducible; setting `WAGER_REFIT=1` re-runs the
# sampler.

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


def _resolve_cache_path(filename: str) -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parent / "data" / filename
    for base in (Path("docs/tutorials"), Path("tutorials"), Path(".")):
        if (base / "data" / filename).exists():
            return base / "data" / filename
    return Path("data") / filename


CACHE_PATH = _resolve_cache_path("weather_insurance_posterior.nc")


def fit_frost_model(
    years: np.ndarray,
    temps: np.ndarray,
    *,
    target_year: float = 2026.0,
    n_chains: int = 4,
    n_warmup: int = 2000,
    n_draws: int = 1000,
    thin: int = 5,
    seed: int = 2026,
) -> xr.Dataset:
    x_dec = (years - 2003.0) / 10.0
    x_next = (target_year - 2003.0) / 10.0

    def log_posterior(theta: np.ndarray) -> float:
        alpha, beta, log_sigma, log_nu_m2 = theta
        sigma, nu_m2 = np.exp(log_sigma), np.exp(log_nu_m2)
        if not (1e-4 < sigma < 100.0 and 1e-3 < nu_m2 < 500.0):
            return -np.inf
        ll = np.sum(
            stats.t.logpdf(temps, df=nu_m2 + 2.0, loc=alpha + beta * x_dec, scale=sigma)
        )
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
    assert map_res.success, map_res.message
    map_th, dim = map_res.x, map_res.x.size
    scale = 2.38**2 / dim
    chol0 = np.linalg.cholesky(scale * 0.5 * (map_res.hess_inv + map_res.hess_inv.T))

    rng = np.random.default_rng(seed)
    samples = np.empty((n_chains, n_draws, dim), dtype=np.float64)
    half_warm = n_warmup // 2

    for chain in range(n_chains):
        cur = map_th + 0.5 * (chol0 @ rng.normal(size=dim))
        cur_lp, chol = log_posterior(cur), chol0
        warm_buf = np.empty((n_warmup, dim), dtype=np.float64)
        for step in range(n_warmup + n_draws * thin):
            prop = cur + chol @ rng.normal(size=dim)
            prop_lp = log_posterior(prop)
            if np.log(rng.random()) < prop_lp - cur_lp:
                cur, cur_lp = prop, prop_lp
            if step < n_warmup:
                warm_buf[step] = cur
                if step in (half_warm - 1, n_warmup - 1):
                    win = warm_buf[step - half_warm + 1 : step + 1]
                    chol = np.linalg.cholesky(
                        scale * (np.cov(win.T) + 1e-6 * np.eye(dim))
                    )
            elif (step - n_warmup) % thin == 0:
                samples[chain, (step - n_warmup) // thin] = cur

    alpha, beta = samples[:, :, 0], samples[:, :, 1]
    sigma, nu = np.exp(samples[:, :, 2]), np.exp(samples[:, :, 3]) + 2.0
    station_temp = alpha + beta * x_next + sigma * rng.standard_t(df=nu)
    basis_error = rng.normal(-0.6, 0.70, size=(n_chains, n_draws))
    harvest_value = rng.lognormal(np.log(320.0), 0.12, size=(n_chains, n_draws))

    return xr.Dataset(
        {
            k: (("chain", "draw"), v)
            for k, v in {
                "alpha": alpha,
                "beta": beta,
                "sigma": sigma,
                "nu": nu,
                "station_temp": station_temp,
                "basis_error": basis_error,
                "harvest_value": harvest_value,
            }.items()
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
def _gbp(val: float, *, signed: bool = False) -> str:
    if val < 0.0:
        return f"-£{abs(val):.2f}k"
    return f"{'+£' if signed else '£'}{val:.2f}k"


def _glue_all(mapping: dict[str, object]) -> None:
    for key, value in mapping.items():
        glue(key, value, display=False)


orchard_draws = posterior["station_temp"] + posterior["basis_error"]
_glue_all(
    {
        "weather_beta_mean": f"{float(posterior['beta'].mean()):+.2f}",
        "weather_beta_sd": float(posterior["beta"].std()),
        "weather_sigma_mean": float(posterior["sigma"].mean()),
        "weather_nu_median": float(posterior["nu"].median()),
        "weather_station_mean": float(posterior["station_temp"].mean()),
        "weather_station_q05": float(posterior["station_temp"].quantile(0.05)),
        "weather_orchard_q05": float(orchard_draws.quantile(0.05)),
        "weather_p_frost_15": 100.0 * float((orchard_draws < -1.5).mean()),
        "weather_p_frost_25": 100.0 * float((orchard_draws < -2.5).mean()),
    }
)

# %% [markdown]
# The fitted climate posterior estimates a modest warming trend of
# {glue:text}`weather_beta_mean` ± {glue:text}`weather_beta_sd:.2f` °C per
# decade alongside an interannual scale of {glue:text}`weather_sigma_mean:.2f` °C
# and median Student-$t$ degrees of freedom {glue:text}`weather_nu_median:.1f`.
# Even with warming, interannual variability dominates the 2026 outlook: the
# regional HadCET predictive mean sits at {glue:text}`weather_station_mean:.2f` °C
# with a 5th percentile of {glue:text}`weather_station_q05:.2f` °C. Once valley
# cold-air pooling is added, the orchard's 5th percentile drops to
# {glue:text}`weather_orchard_q05:.2f` °C, giving an
# {glue:text}`weather_p_frost_15:.1f`% chance of dropping below $-1.5\,^\circ\text{C}$
# and a {glue:text}`weather_p_frost_25:.1f`% chance of a severe freeze below
# $-2.5\,^\circ\text{C}$.
#
# ## Orchard economics and candidate actions
#
# Passing `posterior` to `wager.Belief.from_dataset` wraps the four-chain draws
# into an immutable belief preserving `("chain", "draw")` structure for
# split-chain effective sample size and Monte Carlo standard error diagnostics
# following {cite:t}`weather-vehtari2021rank`. Draws from PyMC, NumPyro, Stan,
# or ensemble weather forecast systems can be ingested identically through
# `wager.Belief.from_datatree` or `wager.Belief.from_inferencedata`.
#
# Crop loss follows a logistic blossom-and-fruitlet injury curve incorporating
# radiative-frost field safety margins across the mid-April to May full-bloom
# and post-bloom fruit-set window following {cite:t}`weather-snyder2005frost`,
# reaching 10% damage near $-1.5\,^\circ\text{C}$, 50% at $-2.4\,^\circ\text{C}$,
# and 90% near $-3.3\,^\circ\text{C}$. Fixed pre-harvest operating expenses and
# seasonal loan repayments total £190k, so net seasonal farm profit in thousands
# of pounds equals surviving harvest revenue plus any insurance payout minus
# protection outlays and fixed obligations.
#
# Before budburst, the grower commits to one of four discrete actions.
# Remaining `uninsured` avoids upfront outlays yet leaves the farm fully exposed
# to deep frost. Buying `parametric_cover` pays a £23.5k commercial premium for
# an index contract settling on `station_temp` that pays £80k per degree below
# $-0.5\,^\circ\text{C}$ up to a £240k cap. Leasing `frost_fans` costs £36.0k
# for wind machines that raise effective orchard temperature by
# $2.0\,^\circ\text{C}$ directly on site, eliminating basis risk. Finally,
# `fans_plus_cover` pairs the wind machines with a catastrophic parametric layer
# costing £8.2k that pays £75k per degree below $-1.5\,^\circ\text{C}$ up to a
# £180k cap.

# %%
FIXED_COST, PARAMETRIC_PREMIUM, FAN_COST, CAT_PREMIUM = 190.0, 23.5, 36.0, 8.2

# Each action maps to (warming_lift_C, upfront_outlay_k, optional (strike, tick, cap)).
ACTION_SPECS: dict[str, tuple[float, float, tuple[float, float, float] | None]] = {
    "uninsured": (0.0, 0.0, None),
    "parametric_cover": (0.0, PARAMETRIC_PREMIUM, (-0.5, 80.0, 240.0)),
    "frost_fans": (2.0, FAN_COST, None),
    "fans_plus_cover": (2.0, FAN_COST + CAT_PREMIUM, (-1.5, 75.0, 180.0)),
}


def blossom_damage(temp: xr.DataArray) -> xr.DataArray:
    return 1.0 / (1.0 + np.exp(2.4 * (temp + 2.4)))


def index_payout(
    station_temp: xr.DataArray, *, strike: float, tick: float, cap: float
) -> xr.DataArray:
    return np.minimum(cap, tick * np.maximum(0.0, strike - station_temp))


def seasonal_profit(action: str, draws: xr.Dataset) -> xr.DataArray:
    lift, outlay, contract = ACTION_SPECS[action]
    effective_temp = draws["station_temp"] + draws["basis_error"] + lift
    payout = (
        0.0
        if contract is None
        else index_payout(
            draws["station_temp"],
            strike=contract[0],
            tick=contract[1],
            cap=contract[2],
        )
    )
    return (
        draws["harvest_value"] * (1.0 - blossom_damage(effective_temp))
        + payout
        - outlay
        - FIXED_COST
    )


belief = wager.Belief.from_dataset(posterior)
frost_decision = wager.Decision(
    belief, actions=list(ACTION_SPECS), payoff=seasonal_profit
)

ev_result = frost_decision.solve(wager.ExpectedValue())
ev_result

# %% tags=["remove-input"]
assert ev_result.best_action == "uninsured"
st = posterior["station_temp"]
param_contract = ACTION_SPECS["parametric_cover"][2]
cat_contract = ACTION_SPECS["fans_plus_cover"][2]
assert param_contract is not None
assert cat_contract is not None
fair_param = float(
    index_payout(
        st, strike=param_contract[0], tick=param_contract[1], cap=param_contract[2]
    ).mean()
)
fair_cat = float(
    index_payout(
        st, strike=cat_contract[0], tick=cat_contract[1], cap=cat_contract[2]
    ).mean()
)
ev_tbl = ev_result.table
_glue_all(
    {
        "weather_param_loading": 100.0 * (PARAMETRIC_PREMIUM / fair_param - 1.0),
        "weather_cat_loading": 100.0 * (CAT_PREMIUM / fair_cat - 1.0),
        "weather_ev_best_score": _gbp(float(ev_result.best_score)),
        "weather_ev_best_se": _gbp(float(ev_tbl["mc_se"].sel(action="uninsured"))),
        "weather_ev_param_diff": _gbp(
            float(-ev_tbl["diff"].sel(action="parametric_cover"))
        ),
        "weather_ev_param_diff_se": _gbp(
            float(ev_tbl["diff_se"].sel(action="parametric_cover"))
        ),
    }
)

# %% [markdown]
# Under risk-neutral expected profit, remaining `uninsured` leads at
# {glue:text}`weather_ev_best_score` ± {glue:text}`weather_ev_best_se`, ahead of
# `parametric_cover` by {glue:text}`weather_ev_param_diff` ±
# {glue:text}`weather_ev_param_diff_se`. Relative to posterior-predictive
# expected payouts, the commercial premiums represent a
# {glue:text}`weather_param_loading:.1f`% loading on `parametric_cover` and a
# {glue:text}`weather_cat_loading:.1f`% loading on the catastrophic layer in
# `fans_plus_cover`. Because index premiums carry positive loading and wind
# machines must be leased before frost arrives, every protective action reduces
# expected seasonal profit.
#
# ## Comparing risk preferences and the cost of basis risk
#
# A family-owned orchard rarely evaluates ruinous losses linearly. Calling
# `Decision.compare` evaluates all four actions side by side across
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
assert risk_comparison.winners == {
    "expected_value": "uninsured",
    "cara(0.004)": "parametric_cover",
    "mean_cvar(0.05, w=0.5)": "fans_plus_cover",
    "cvar(0.05)": "fans_plus_cover",
}
sc = risk_comparison.table["score"]
cara_param = float(sc.sel(criterion="cara(0.004)", action="parametric_cover"))
cara_unins = float(sc.sel(criterion="cara(0.004)", action="uninsured"))
cara_fans = float(sc.sel(criterion="cara(0.004)", action="frost_fans"))
_glue_all(
    {
        "weather_cara_param": _gbp(cara_param),
        "weather_cara_unins": _gbp(cara_unins),
        "weather_cara_gain_unins": _gbp(cara_param - cara_unins),
        "weather_cara_gain_fans": _gbp(cara_param - cara_fans),
        "weather_cvar_unins_loss": _gbp(
            abs(float(sc.sel(criterion="cvar(0.05)", action="uninsured")))
        ),
        "weather_cvar_param_loss": _gbp(
            abs(float(sc.sel(criterion="cvar(0.05)", action="parametric_cover")))
        ),
        "weather_cvar_fans_loss": _gbp(
            abs(float(sc.sel(criterion="cvar(0.05)", action="frost_fans")))
        ),
        "weather_cvar_hybrid": _gbp(
            float(sc.sel(criterion="cvar(0.05)", action="fans_plus_cover")), signed=True
        ),
    }
)

# %% [markdown]
# Risk preferences partition the decision cleanly. Moderate risk aversion under
# `CARA(0.004)` shifts the choice from `uninsured` at
# {glue:text}`weather_cara_unins` to `parametric_cover` at
# {glue:text}`weather_cara_param`, raising the certainty equivalent by
# {glue:text}`weather_cara_gain_unins` over remaining uninsured and by
# {glue:text}`weather_cara_gain_fans` over leasing `frost_fans`. Once tail
# outcomes receive direct weight under `MeanCVaR(0.05, w=0.5)` or `CVaR(0.05)`,
# however, basis risk becomes decisive: in the worst 5% of seasons, valley cold
# pooling leaves `parametric_cover` with an average loss of
# {glue:text}`weather_cvar_param_loss` compared with
# {glue:text}`weather_cvar_unins_loss` uninsured and
# {glue:text}`weather_cvar_fans_loss` under `frost_fans`. Combining on-site
# warming with catastrophic cover under `fans_plus_cover` lifts the worst 5%
# tail into positive profit at {glue:text}`weather_cvar_hybrid`, echoing the
# finding of {cite:t}`weather-clarke2016theory` that strong downside aversion
# penalises standalone index insurance when basis risk is present.
#
# ## Enforcing a farm solvency constraint
#
# Even an expected-profit maximiser rarely operates without lender covenants.
# Suppose the grower's credit facility requires at least a 95% posterior
# probability of covering all £190k of fixed operating and debt-service
# obligations, so net seasonal profit must remain non-negative with probability
# at least 0.95. Passing a `wager.Constraint` on
# `wager.ThresholdProbability(threshold=0.0)` into `Decision.solve` evaluates
# every action's solvency probability and restricts selection to feasible
# choices.

# %%
solvency_probs = frost_decision.solve(wager.ThresholdProbability(threshold=0.0))
solvency_probs

# %%
solvency_covenant = wager.Constraint(
    wager.ThresholdProbability(threshold=0.0), lower=0.95
)
constrained_ev = frost_decision.solve(
    wager.ExpectedValue(), constraints=[solvency_covenant]
)
constrained_ev

# %% tags=["remove-input"]
assert constrained_ev.best_action == "frost_fans"
sp, ct = solvency_probs.table["score"], constrained_ev.table
_glue_all(
    {
        "weather_p_solv_unins": 100.0 * float(sp.sel(action="uninsured")),
        "weather_p_solv_param": 100.0 * float(sp.sel(action="parametric_cover")),
        "weather_p_solv_fans": 100.0 * float(sp.sel(action="frost_fans")),
        "weather_p_solv_hybrid": 100.0 * float(sp.sel(action="fans_plus_cover")),
        "weather_const_best_score": _gbp(float(constrained_ev.best_score)),
        "weather_const_best_se": _gbp(float(ct["mc_se"].sel(action="frost_fans"))),
        "weather_const_gap_hybrid": _gbp(
            float(-ct["diff"].sel(action="fans_plus_cover"))
        ),
        "weather_const_gap_hybrid_se": _gbp(
            float(ct["diff_se"].sel(action="fans_plus_cover"))
        ),
    }
)

# %% [markdown]
# Solvency probabilities reveal the operational consequence of basis risk.
# Remaining `uninsured` breaks even in only {glue:text}`weather_p_solv_unins:.1f`%
# of draws, and `parametric_cover` reaches {glue:text}`weather_p_solv_param:.1f`%,
# falling short of the 95% covenant because severe local frosts can still occur
# when the regional index triggers an inadequate payout. Both `frost_fans` at
# {glue:text}`weather_p_solv_fans:.1f`% and `fans_plus_cover` at
# {glue:text}`weather_p_solv_hybrid:.1f`% satisfy the covenant. Among feasible
# choices, `frost_fans` maximises expected profit at
# {glue:text}`weather_const_best_score` ± {glue:text}`weather_const_best_se`,
# outperforming `fans_plus_cover` by {glue:text}`weather_const_gap_hybrid` ±
# {glue:text}`weather_const_gap_hybrid_se`. Every one of the four actions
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
# Evaluating Value of Information across all four actions assumes that
# commercial parametric tariffs are posted at fixed seasonal rates before the
# grower acquires a private early-spring outlook. If the insurer observes the
# same forecast and reprices premiums before purchase, forecast value arises
# purely from the operational decision between `uninsured` and `frost_fans`,
# which we report alongside the full-menu figures below.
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

# %%
ops_decision = wager.Decision(
    belief, actions=["uninsured", "frost_fans"], payoff=seasonal_profit
)
ops_evpi = ops_decision.evpi()
ops_evpi

# %% tags=["remove-input"]
_glue_all(
    {
        "weather_evpi_ev": _gbp(float(evpi_neutral.value)),
        "weather_evpi_ev_se": _gbp(float(evpi_neutral.mc_se)),
        "weather_evpi_ops": _gbp(float(ops_evpi.value)),
        "weather_evpi_ops_se": _gbp(float(ops_evpi.mc_se)),
        "weather_evpi_cara": _gbp(float(evpi_cara.value)),
        "weather_evpi_cara_se": _gbp(float(evpi_cara.mc_se)),
        "weather_evpi_mcvar": _gbp(float(evpi_mcvar.value)),
        "weather_evpi_mcvar_se": _gbp(float(evpi_mcvar.mc_se)),
    }
)

# %% [markdown]
# Under fixed early-spring tariff premiums, knowing the upcoming season's exact
# frost and market realisation before acting is worth
# {glue:text}`weather_evpi_ev` ± {glue:text}`weather_evpi_ev_se` to a
# risk-neutral grower. Restricting the choice to operational frost-fan leasing
# against remaining uninsured—removing the ability to time fixed-tariff
# insurance—still yields an EVPI of {glue:text}`weather_evpi_ops` ±
# {glue:text}`weather_evpi_ops_se`. Risk aversion raises willingness to pay for
# climate foresight further still: risk-aware EVPI climbs to
# {glue:text}`weather_evpi_cara` ± {glue:text}`weather_evpi_cara_se` under
# `CARA(0.004)` and {glue:text}`weather_evpi_mcvar` ±
# {glue:text}`weather_evpi_mcvar_se` under `MeanCVaR(0.05, w=0.5)`, reflecting
# the extra value of avoiding worst-case frost losses without paying for
# protection in benign years.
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
_glue_all(
    {
        "weather_evppi_st": _gbp(float(evppi_station.value)),
        "weather_evppi_st_se": _gbp(float(evppi_station.mc_se)),
        "weather_evppi_st_pct": 100.0
        * float(evppi_station.value)
        / float(evpi_neutral.value),
        "weather_evppi_basis": _gbp(float(evppi_basis.value)),
        "weather_evppi_basis_se": _gbp(float(evppi_basis.mc_se)),
        "weather_evppi_harv": _gbp(float(evppi_harvest.value)),
        "weather_evppi_harv_se": _gbp(float(evppi_harvest.mc_se)),
    }
)

# %% [markdown]
# Regional late-spring temperature `station_temp` accounts for
# {glue:text}`weather_evppi_st_pct:.1f`% of total EVPI at
# {glue:text}`weather_evppi_st` ± {glue:text}`weather_evppi_st_se`. Resolving
# the site microclimate anomaly `basis_error` alone yields a smaller gain of
# {glue:text}`weather_evppi_basis` ± {glue:text}`weather_evppi_basis_se`,
# because knowing whether severe cold-air pooling occurs in the valley indicates
# when leasing wind machines beats staying uninsured. By contrast,
# `harvest_value` produces an unclamped cross-fitted estimate of
# {glue:text}`weather_evppi_harv` ± {glue:text}`weather_evppi_harv_se`,
# confirming that wholesale apple price uncertainty does not change the optimal
# frost action.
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
# We compare two pre-season purchases: a £4.0k commercial sub-seasonal frost
# outlook predicting `station_temp` with forecast error standard deviation
# $0.85\,^\circ\text{C}$, and a £28.0k bespoke dynamical downscaling and orchard
# microclimate package predicting `station_temp` to $0.35\,^\circ\text{C}$ and
# `basis_error` to $0.45\,^\circ\text{C}$.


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


outlook_evsi = frost_decision.evsi(simulate=subseasonal_outlook, seed=42, cost=4.0)
outlook_evsi

# %%
bespoke_evsi = frost_decision.evsi(
    simulate=bespoke_forecast_package, seed=42, cost=28.0
)
bespoke_evsi

# %%
ops_outlook = ops_decision.evsi(simulate=subseasonal_outlook, seed=42, cost=4.0)
ops_outlook

# %% tags=["remove-input"]
_glue_all(
    {
        "weather_evsi_out": _gbp(float(outlook_evsi.value)),
        "weather_evsi_out_se": _gbp(float(outlook_evsi.mc_se)),
        "weather_enbs_out": _gbp(float(outlook_evsi.net_benefit or 0.0), signed=True),
        "weather_ops_evsi_out": _gbp(float(ops_outlook.value)),
        "weather_ops_evsi_out_se": _gbp(float(ops_outlook.mc_se)),
        "weather_ops_enbs_out": _gbp(
            float(ops_outlook.net_benefit or 0.0), signed=True
        ),
        "weather_evsi_besp": _gbp(float(bespoke_evsi.value)),
        "weather_evsi_besp_se": _gbp(float(bespoke_evsi.mc_se)),
        "weather_enbs_besp": _gbp(float(bespoke_evsi.net_benefit or 0.0), signed=True),
        "weather_extra_evsi": _gbp(
            float(bespoke_evsi.value) - float(outlook_evsi.value)
        ),
        "weather_extra_fee": _gbp(
            float(bespoke_evsi.cost or 0.0) - float(outlook_evsi.cost or 0.0)
        ),
    }
)

# %% [markdown]
# The £4.0k sub-seasonal frost outlook delivers an EVSI of
# {glue:text}`weather_evsi_out` ± {glue:text}`weather_evsi_out_se` and an ENBS of
# {glue:text}`weather_enbs_out` under fixed seasonal tariffs; even when
# restricted purely to the operational wind-machine choice, its EVSI is
# {glue:text}`weather_ops_evsi_out` ± {glue:text}`weather_ops_evsi_out_se` and
# its ENBS remains {glue:text}`weather_ops_enbs_out`. Commissioning the £28.0k
# bespoke dynamical and microclimate package raises EVSI to
# {glue:text}`weather_evsi_besp` ± {glue:text}`weather_evsi_besp_se`, adding
# only {glue:text}`weather_extra_evsi` of decision value for an extra
# {glue:text}`weather_extra_fee` in fees and pushing ENBS to
# {glue:text}`weather_enbs_besp`.
#
# ## References
#
# ```{bibliography}
# :keyprefix: weather-
# :filter: docname in docnames
# ```
