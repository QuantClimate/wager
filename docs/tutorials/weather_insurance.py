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

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore", module="pytensor")
for _name in ("pytensor", "matplotlib.font_manager"):
    logging.getLogger(_name).setLevel(logging.ERROR)

import pymc as _pymc

logging.getLogger(_pymc.__name__).setLevel(logging.ERROR)

# %% [markdown]
# # Parametric Frost Protection and Weather Insurance
#
# Perennial fruit growers face acute, asymmetric weather risk during the
# late-spring blossom window. A single radiative-frost night after budburst can
# destroy most of a harvest, while regional weather stations used to settle
# parametric index contracts often sit warmer than valley-floor orchards where
# cold air pools overnight, creating basis risk precisely when protection
# matters most.
#
# This case study answers one operational question for a 40-hectare Central
# England apple orchard: which frost protection action best balances seasonal
# expected profit against worst-5% frost-year cashflow, and whether a
# pre-season frost outlook is worth its fee to guide active wind-machine
# leasing. We fit a Bayesian Student-$t$ warming-trend model in PyMC to 45
# seasons of daily minimum temperatures from the UK Met Office Hadley Centre
# Central England Temperature series, known as HadCET and documented by
# {cite:t}`weather-parker2005uncertainties`. Passing the four-chain NUTS
# posterior-predictive draws into `wager`, we select a protection plan under
# `MeanCVaR` and value pre-season forecasts on the operational wind-machine
# choice via EVPPI, EVSI, and ENBS.

# %%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import xarray as xr
from myst_nb import glue
from qc_core import plotting
from scipy import stats

import wager

plotting.use_ledger_style()
PALETTE = plotting.palette()

# %% [markdown]
# ## Observed climate record and Bayesian frost model
#
# Across the mid-April to May full-bloom and post-bloom fruit-set window,
# controlled-chamber critical temperatures for apple blossoms begin near
# $-2.2\,^\circ\text{C}$, while post-bloom fruitlets and radiative-frost field
# safety margins raise practical injury thresholds closer to
# $-1.5\,^\circ\text{C}$, as documented in Table 4.7 of
# {cite:t}`weather-snyder2005frost`. The series below gives the observed
# seasonal minimum daily temperature between 15 April and 31 May from 1981 to
# 2025 from the official HadCET file `mintemp_daily_totals.txt`, ranging from
# $-2.2\,^\circ\text{C}$ in 1997 to $+3.8\,^\circ\text{C}$ in 2006 and 2007,
# with 21 seasons dropping below freezing.
#
# To project 2026 under gradual warming and heavy cold outbreaks, we model each
# seasonal minimum $y_t$ with a Student-$t$ trend over decades centred at 2003,
# $x_t = (\text{year}_t - 2003) / 10$,
#
# $$
# y_t \sim \text{Student-}t\bigl(\nu,\; \alpha + \beta x_t,\; \sigma\bigr),
# $$
#
# with weakly informative priors $\alpha \sim \mathcal{N}(0.5, 2.0^2)$,
# $\beta \sim \mathcal{N}(0.2, 0.5^2)$, $\sigma \sim \text{HalfNormal}(2.0)$,
# and $\nu - 2 \sim \text{Gamma}(2.0, 1/6)$ for finite variance with heavy
# tails. The same PyMC model declares three 2026 predictive nodes:
# `station_temp` at $x_{2026} = 2.3$ for the HadCET index; `basis_error` from
# $\mathcal{N}(-0.6, 0.70^2)\,^\circ\text{C}$ for valley cold-air pooling,
# introducing basis risk as analysed by {cite:t}`weather-clarke2016theory`; and
# `harvest_value` from $\text{LogNormal}(\log 320, 0.12^2)$ in thousands of
# pounds for frost-free revenue. Four NUTS chains draw 1,000 samples each after
# 1,000 tuning steps; draws are cached to disk for reproducible builds and
# re-sampled when `WAGER_REFIT=1`.

# %%
# Verified UK Met Office HadCET seasonal minimum daily temperatures (°C),
# 15 April to 31 May, 1981-2025 (Parker and Horton, 2005), grouped by decade.
OBS_YEARS = np.arange(1981, 2026, dtype=np.float64)
DECADE_INDEX = (OBS_YEARS - 2003.0) / 10.0
NEXT_DECADE = (2026.0 - 2003.0) / 10.0
HADCET_SPRING_MIN = np.fromstring(
    """
    -0.9 -0.6  0.5  0.1 -1.9  2.1  1.3 -1.2 -1.2  1.3
    -1.2  1.7  1.7  0.7 -2.1 -0.4 -2.2  0.1 -2.0 -1.1
    -0.1  0.0  2.0  1.8 -0.4  3.8  3.8 -0.5  3.0 -0.2
     1.4 -1.4  0.9  0.6  0.2 -1.1 -0.4  1.6  1.5 -0.7
    -1.3  0.9 -0.7  0.7  2.4
    """,
    sep=" ",
)
POSTERIOR_VARS = [
    "alpha",
    "beta",
    "sigma",
    "nu",
    "station_temp",
    "basis_error",
    "harvest_value",
]


def _resolve_cache_path(filename: str) -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parent / "data" / filename
    for base in (Path("docs/tutorials"), Path("tutorials"), Path(".")):
        if (base / "data" / filename).exists():
            return base / "data" / filename
    return Path("data") / filename


CACHE_PATH = _resolve_cache_path("weather_insurance_posterior.nc")

with pm.Model() as frost_model:
    alpha = pm.Normal("alpha", mu=0.5, sigma=2.0)
    beta = pm.Normal("beta", mu=0.2, sigma=0.5)
    sigma = pm.HalfNormal("sigma", sigma=2.0)
    nu_m2 = pm.Gamma("nu_m2", alpha=2.0, beta=1.0 / 6.0)
    nu = pm.Deterministic("nu", nu_m2 + 2.0)
    pm.StudentT(
        "obs",
        nu=nu,
        mu=alpha + beta * DECADE_INDEX,
        sigma=sigma,
        observed=HADCET_SPRING_MIN,
    )
    station_temp = pm.StudentT(
        "station_temp", nu=nu, mu=alpha + beta * NEXT_DECADE, sigma=sigma
    )
    basis_error = pm.Normal("basis_error", mu=-0.6, sigma=0.70)
    harvest_value = pm.LogNormal("harvest_value", mu=np.log(320.0), sigma=0.12)

if CACHE_PATH.exists() and os.environ.get("WAGER_REFIT") != "1":
    with xr.open_dataset(CACHE_PATH, engine="scipy") as ds:
        posterior = ds.load()
else:
    with frost_model:
        raw_idata = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            cores=1,
            target_accept=0.9,
            random_seed=2026,
            progressbar=False,
        )
    posterior = raw_idata["posterior"].dataset[POSTERIOR_VARS].copy()
    posterior.attrs.clear()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    posterior.to_netcdf(CACHE_PATH, engine="scipy")

idata = xr.DataTree.from_dict({"posterior": posterior})


# %% tags=["remove-input"]
def _gbp(val: float, *, signed: bool = False) -> str:
    return f"-£{abs(val):.2f}k" if val < 0 else f"{'+£' if signed else '£'}{val:.2f}k"


def _glue_all(mapping: dict[str, object]) -> None:
    for key, value in mapping.items():
        glue(key, value, display=False)


orchard_draws = posterior["station_temp"] + posterior["basis_error"]
p_frost_15 = 100.0 * float((orchard_draws < -1.5).mean())
_glue_all(
    {
        "weather_beta_mean": f"{float(posterior['beta'].mean()):+.2f}",
        "weather_beta_sd": float(posterior["beta"].std()),
        "weather_sigma_mean": float(posterior["sigma"].mean()),
        "weather_nu_median": float(posterior["nu"].median()),
        "weather_station_mean": float(posterior["station_temp"].mean()),
        "weather_station_q05": float(posterior["station_temp"].quantile(0.05)),
        "weather_orchard_q05": float(orchard_draws.quantile(0.05)),
        "weather_p_frost_15": p_frost_15,
        "weather_p_frost_25": 100.0 * float((orchard_draws < -2.5).mean()),
    }
)

# %%
yr = np.linspace(1981.0, 2026.0, 91)
a_s, b_s = posterior["alpha"].values.ravel(), posterior["beta"].values.ravel()
trend = a_s[:, None] + b_s[:, None] * ((yr - 2003.0) / 10.0)[None, :]
lo, hi = np.quantile(trend, [0.05, 0.95], axis=0)
tg = np.linspace(-6.0, 6.0, 300)
st_kde = stats.gaussian_kde(posterior["station_temp"].values.ravel())(tg)
or_kde = stats.gaussian_kde(orchard_draws.values.ravel())(tg)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
ax1.fill_between(yr, lo, hi, color="oxblood", alpha=0.16, lw=0, label="90% band")
ax1.plot(yr, trend.mean(axis=0), color="oxblood", lw=2.0, label="Posterior mean")
ax1.scatter(OBS_YEARS, HADCET_SPRING_MIN, color="ink", s=22, alpha=0.8, zorder=3)
ax1.axhline(-1.5, color="warning", ls="--", lw=1.2, label="-1.5 °C threshold")
ax1.set(xlabel="Year", ylabel="Seasonal minimum (°C)", xlim=(1980, 2027))
ax1.legend(loc="upper left")
plotting.serif_title("Central England late-spring minima, 1981-2025", ax1)

ax2.plot(tg, st_kde, color="muted", ls="--", lw=1.8, label="HadCET station")
ax2.plot(tg, or_kde, color="oxblood", lw=2.1, label="Orchard with pooling")
ax2.fill_between(tg, 0.0, or_kde, where=tg <= -1.5, color="oxblood", alpha=0.16, lw=0)
ax2.axvline(-1.5, color="warning", ls="--", lw=1.2)
arr = {"arrowstyle": "->", "color": "oxblood", "lw": 0.9}
ax2.annotate(
    f"{p_frost_15:.1f}% below -1.5 °C",
    xy=(-2.1, 0.085),
    xytext=(-5.7, 0.17),
    color="oxblood",
    fontsize=8.5,
    arrowprops=arr,
)
ax2.set(xlabel="2026 minimum (°C)", ylabel="Density", xlim=(-6, 6), ylim=(0, 0.30))
ax2.legend(loc="upper right")
plotting.serif_title("2026 predictive temperature and basis risk", ax2)
plt.show()

# %% [markdown]
# The PyMC posterior estimates a modest warming trend of
# {glue:text}`weather_beta_mean` ± {glue:text}`weather_beta_sd:.2f` °C per
# decade alongside an interannual scale of {glue:text}`weather_sigma_mean:.2f` °C
# and median degrees of freedom {glue:text}`weather_nu_median:.1f`. Year-to-year
# swings still dominate 2026: HadCET has a predictive mean of
# {glue:text}`weather_station_mean:.2f` °C and 5th percentile of
# {glue:text}`weather_station_q05:.2f` °C, while cold-air pooling pulls the
# orchard's 5th percentile to {glue:text}`weather_orchard_q05:.2f` °C, leaving a
# {glue:text}`weather_p_frost_15:.1f`% chance below $-1.5\,^\circ\text{C}$ and a
# {glue:text}`weather_p_frost_25:.1f`% chance of a severe freeze below
# $-2.5\,^\circ\text{C}$.
#
# ## Selecting a frost protection plan under tail risk
#
# Passing `idata` to `wager.Belief.from_datatree` wraps the four-chain draws
# into an immutable belief preserving `("chain", "draw")` structure for
# split-chain effective sample size and Monte Carlo standard error diagnostics
# following {cite:t}`weather-vehtari2021rank`. Crop loss follows a logistic
# injury curve incorporating radiative-frost field safety margins from
# {cite:t}`weather-snyder2005frost`, reaching 10% damage near
# $-1.5\,^\circ\text{C}$, 50% at $-2.4\,^\circ\text{C}$, and 90% near
# $-3.3\,^\circ\text{C}$. Fixed operating expenses and seasonal debt repayments
# total £190k, so net seasonal payoff in thousands of pounds equals surviving
# harvest revenue plus any insurance payout minus outlays and fixed costs.
#
# Before budburst, the grower selects one of four actions. Remaining `uninsured`
# pays nothing upfront yet leaves the orchard exposed to deep frost. Buying
# `parametric_cover` costs £23.5k for a `station_temp` index paying £80k per
# degree below $-0.5\,^\circ\text{C}$ up to £240k. Leasing `frost_fans` costs
# £36.0k for wind machines that warm the orchard by $2.0\,^\circ\text{C}$ on
# site, removing radiative basis risk. Pairing them in `fans_plus_cover` adds a
# £8.2k catastrophic layer paying £75k per degree below $-1.5\,^\circ\text{C}$
# up to £180k. We solve under `MeanCVaR(alpha=0.05, risk_weight=0.5)` to weigh
# expected profit equally against worst-5% cashflow following
# {cite:t}`weather-rockafellar2000cvar`.

# %%
FIXED_COST, PARAMETRIC_PREMIUM, FAN_COST, CAT_PREMIUM = 190.0, 23.5, 36.0, 8.2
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
    lift, outlay, spec = ACTION_SPECS[action]
    eff_temp = draws["station_temp"] + draws["basis_error"] + lift
    payout = (
        0.0
        if spec is None
        else index_payout(
            draws["station_temp"], strike=spec[0], tick=spec[1], cap=spec[2]
        )
    )
    revenue = draws["harvest_value"] * (1.0 - blossom_damage(eff_temp))
    return revenue + payout - outlay - FIXED_COST


belief = wager.Belief.from_datatree(idata, group="posterior")
frost_decision = wager.Decision(
    belief, actions=list(ACTION_SPECS), payoff=seasonal_profit
)
protection_result = frost_decision.solve(wager.MeanCVaR(alpha=0.05, risk_weight=0.5))
protection_result

# %% tags=["remove-input"]
assert protection_result.best_action == "fans_plus_cover"
tbl = protection_result.table
ev, cvar_05 = tbl["expected"], 2.0 * tbl["score"] - tbl["expected"]
assert float(cvar_05.sel(action="fans_plus_cover")) > 0.0


def _a(da: xr.DataArray, action: str) -> float:
    return float(da.sel(action=action))


st = posterior["station_temp"]
pc, cc = ACTION_SPECS["parametric_cover"][2], ACTION_SPECS["fans_plus_cover"][2]
assert pc is not None
assert cc is not None
fair_p = float(index_payout(st, strike=pc[0], tick=pc[1], cap=pc[2]).mean())
fair_c = float(index_payout(st, strike=cc[0], tick=cc[1], cap=cc[2]).mean())
_glue_all(
    {
        "weather_param_loading": 100.0 * (PARAMETRIC_PREMIUM / fair_p - 1.0),
        "weather_cat_loading": 100.0 * (CAT_PREMIUM / fair_c - 1.0),
        "weather_mcvar_hybrid": _gbp(_a(tbl["score"], "fans_plus_cover")),
        "weather_mcvar_hybrid_se": _gbp(_a(tbl["mc_se"], "fans_plus_cover")),
        "weather_mcvar_fans_gap": _gbp(-_a(tbl["diff"], "frost_fans")),
        "weather_mcvar_fans_gap_se": _gbp(_a(tbl["diff_se"], "frost_fans")),
        "weather_ev_unins": _gbp(_a(ev, "uninsured")),
        "weather_ev_hybrid": _gbp(_a(ev, "fans_plus_cover")),
        "weather_ev_tradeoff": _gbp(_a(ev, "uninsured") - _a(ev, "fans_plus_cover")),
        "weather_cvar_unins": _gbp(_a(cvar_05, "uninsured")),
        "weather_cvar_param": _gbp(_a(cvar_05, "parametric_cover")),
        "weather_cvar_fans": _gbp(_a(cvar_05, "frost_fans")),
        "weather_cvar_hybrid": _gbp(_a(cvar_05, "fans_plus_cover"), signed=True),
        "weather_cvar_lift": _gbp(
            _a(cvar_05, "fans_plus_cover") - _a(cvar_05, "uninsured")
        ),
    }
)

# %%
pg = np.linspace(-260.0, 220.0, 320)
styles = {
    "fans_plus_cover": ("oxblood", "-", 2.3, (8, 8, "left")),
    "frost_fans": (PALETTE[1], "-", 1.6, (8, 6, "left")),
    "parametric_cover": ("warning", "--", 1.6, (8, -14, "left")),
    "uninsured": ("muted", ":", 1.6, (-8, 8, "right")),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
for act, (col, ls, lw, _) in styles.items():
    kde = stats.gaussian_kde(seasonal_profit(act, posterior).values.ravel())(pg)
    ax1.plot(pg, kde, color=col, ls=ls, lw=lw, label=act)
ax1.axvline(0.0, color="ink", ls=":", lw=1.0, alpha=0.6)
ax1.set(xlabel="Seasonal net profit (£k)", ylabel="Density", xlim=(-260, 220))
ax1.legend(loc="upper left")
plotting.serif_title("Seasonal profit distributions across actions", ax1)

ev_x = np.linspace(86.0, 105.0, 100)
contours = (
    (_a(tbl["score"], "fans_plus_cover"), "--", "oxblood"),
    (25, ":", "muted"),
    (-30, ":", "muted"),
)
for lvl, ls, col in contours:
    ax2.plot(ev_x, 2.0 * lvl - ev_x, color=col, ls=ls, lw=1.0, alpha=0.65)
ax2.axhline(0.0, color="ink", ls=":", lw=1.0, alpha=0.55)
for act, (col, _, _, (dx, dy, ha)) in styles.items():
    xv, yv, best = _a(ev, act), _a(cvar_05, act), act == "fans_plus_cover"
    ax2.scatter(xv, yv, color=col, s=85 if best else 50, zorder=5)
    t_kw = {"ha": ha, "fontsize": 8.5, "color": "oxblood" if best else "body"}
    if best:
        t_kw["fontweight"] = "semibold"
    ax2.annotate(act, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points", **t_kw)
ax2.set(
    xlabel="Expected profit (£k)",
    ylabel="Worst-5% CVaR (£k)",
    xlim=(87, 104.5),
    ylim=(-185, 32),
)
plotting.serif_title("Expected profit against worst-5% tail cashflow", ax2)
plt.show()

# %% [markdown]
# Under `MeanCVaR(alpha=0.05, risk_weight=0.5)`, `fans_plus_cover` wins at
# {glue:text}`weather_mcvar_hybrid` ± {glue:text}`weather_mcvar_hybrid_se`,
# ahead of `frost_fans` by {glue:text}`weather_mcvar_fans_gap` ±
# {glue:text}`weather_mcvar_fans_gap_se`. Commercial premiums carry a
# {glue:text}`weather_param_loading:.1f`% loading on `parametric_cover` and a
# {glue:text}`weather_cat_loading:.1f`% loading on the catastrophic layer,
# lowering expected profit by {glue:text}`weather_ev_tradeoff` from
# {glue:text}`weather_ev_unins` `uninsured` to {glue:text}`weather_ev_hybrid`
# under `fans_plus_cover`.
#
# In exchange, worst-5% seasonal cashflow rises by
# {glue:text}`weather_cvar_lift`. Remaining `uninsured` averages
# {glue:text}`weather_cvar_unins`, and standalone `parametric_cover` still
# averages {glue:text}`weather_cvar_param` because valley cold-air pooling
# damages blossoms when HadCET triggers only a partial payout, echoing
# {cite:t}`weather-clarke2016theory`. Active `frost_fans` remove radiative
# basis risk yet still leave {glue:text}`weather_cvar_fans` during extreme
# freezes that overwhelm their $2.0\,^\circ\text{C}$ lift. Pairing wind
# machines with the catastrophic layer in `fans_plus_cover` lifts worst-5%
# profit into positive territory at {glue:text}`weather_cvar_hybrid`, reaching
# the highest `MeanCVaR` contour shown by the dashed oxblood line.
#
# ## Valuing pre-season frost forecasts for wind-machine leasing
#
# Before signing a wind-machine lease in early spring, the grower can buy a
# frost outlook to decide between `uninsured` and `frost_fans`. Restricting
# Value of Information to this operational choice avoids assuming an insurer
# holds parametric tariffs fixed while the grower acts on a private forecast.
#
# Under risk-neutral expected profit, Expected Value of Perfect Information,
# written EVPI and due to {cite:t}`weather-raiffa1961applied`, sets the ceiling
# on any forecast. Expected Value of Partial Perfect Information, written EVPPI,
# isolates the gain from resolving `station_temp` versus `basis_error` via the
# penalised B-spline smoother and chain-aware cross-fitting of
# {cite:t}`weather-strong2014estimating`. Regression-based Expected Value of
# Sample Information, written EVSI after {cite:t}`weather-strong2015estimating`,
# then tests two products against their fees via Expected Net Benefit of
# Sampling, written ENBS: a £4.0k sub-seasonal outlook predicting `station_temp`
# to $0.85\,^\circ\text{C}$, and a £28.0k bespoke dynamical and microclimate
# package predicting `station_temp` to $0.35\,^\circ\text{C}$ and `basis_error`
# to $0.45\,^\circ\text{C}$.

# %%
ops_decision = wager.Decision(
    belief, actions=["uninsured", "frost_fans"], payoff=seasonal_profit
)
ops_evpi = ops_decision.evpi()
ops_evppi_station = ops_decision.evppi("station_temp")
ops_evppi_basis = ops_decision.evppi("basis_error")
ops_evppi_station

# %%
ops_evppi_basis


# %%
def subseasonal_outlook(ds: xr.Dataset, gen: np.random.Generator) -> np.ndarray:
    return gen.normal(ds["station_temp"].values, 0.85)


def bespoke_forecast_package(ds: xr.Dataset, gen: np.random.Generator) -> xr.Dataset:
    st_fc = gen.normal(ds["station_temp"].values, 0.35)
    ba_fc = gen.normal(ds["basis_error"].values, 0.45)
    return xr.Dataset(
        {
            "forecast_station": (("chain", "draw"), st_fc),
            "forecast_basis": (("chain", "draw"), ba_fc),
        }
    )


outlook_evsi = ops_decision.evsi(simulate=subseasonal_outlook, seed=42, cost=4.0)
outlook_evsi

# %%
bespoke_evsi = ops_decision.evsi(simulate=bespoke_forecast_package, seed=42, cost=28.0)
bespoke_evsi

# %% tags=["remove-input"]
assert float(ops_evppi_station.value) > float(ops_evppi_basis.value)
out_enbs = float(outlook_evsi.net_benefit or 0.0)
besp_enbs = float(bespoke_evsi.net_benefit or 0.0)
assert out_enbs > 0.0
assert besp_enbs < 0.0

evpi_v, st_v, ba_v = (
    float(ops_evpi.value),
    float(ops_evppi_station.value),
    float(ops_evppi_basis.value),
)
out_v, besp_v = float(outlook_evsi.value), float(bespoke_evsi.value)
_glue_all(
    {
        "weather_ops_evpi": _gbp(evpi_v),
        "weather_ops_evpi_se": _gbp(float(ops_evpi.mc_se)),
        "weather_evppi_st": _gbp(st_v),
        "weather_evppi_st_se": _gbp(float(ops_evppi_station.mc_se)),
        "weather_evppi_st_pct": 100.0 * st_v / evpi_v,
        "weather_evppi_basis": _gbp(ba_v),
        "weather_evppi_basis_se": _gbp(float(ops_evppi_basis.mc_se)),
        "weather_evsi_out": _gbp(out_v),
        "weather_evsi_out_se": _gbp(float(outlook_evsi.mc_se)),
        "weather_enbs_out": _gbp(out_enbs, signed=True),
        "weather_evsi_besp": _gbp(besp_v),
        "weather_evsi_besp_se": _gbp(float(bespoke_evsi.mc_se)),
        "weather_enbs_besp": _gbp(besp_enbs, signed=True),
        "weather_extra_evsi": _gbp(besp_v - out_v),
        "weather_extra_fee": _gbp(
            float(bespoke_evsi.cost or 0) - float(outlook_evsi.cost or 0)
        ),
    }
)

# %%
rows = [
    ("Perfect foresight (EVPI)", ops_evpi, "ink"),
    ("Regional station temp (EVPPI)", ops_evppi_station, "muted"),
    ("Orchard pooling (EVPPI)", ops_evppi_basis, "muted"),
    ("Sub-seasonal outlook (EVSI)", outlook_evsi, "oxblood"),
    ("Bespoke package (EVSI)", bespoke_evsi, "warning"),
]
y = np.arange(len(rows))
vals, ses = [float(r[1].value) for r in rows], [float(r[1].mc_se) for r in rows]

fig, ax = plt.subplots(figsize=(8.6, 3.6))
bar_kw = {"ecolor": "ink", "capsize": 2.5, "error_kw": {"lw": 1.0}}
ax.barh(y, vals, xerr=ses, height=0.56, color=[r[2] for r in rows], **bar_kw)
ax.axvline(
    vals[0], color="ink", ls=":", lw=1.0, alpha=0.55, zorder=1, label="EVPI ceiling"
)
ax.plot([vals[4], 28.0], [4, 4], color="warning", ls="--", lw=1.0, alpha=0.65)
fee_kw = {"marker": "D", "s": 48, "color": "paper", "edgecolor": "ink", "lw": 1.4}
ax.scatter([4.0, 28.0], [3, 4], zorder=5, label="Quoted forecast fee", **fee_kw)
txt_bg = {"facecolor": "paper", "edgecolor": "none", "pad": 1.2}
for i in range(3):
    ax.text(
        vals[i] + ses[i] + 0.6,
        i,
        f"£{vals[i]:.2f}k",
        va="center",
        fontsize=8.5,
        bbox=txt_bg,
        zorder=4,
    )
out_lbl = f"£{vals[3]:.2f}k vs £4.0k fee (ENBS {_gbp(out_enbs, signed=True)})"
besp_lbl = f"£{vals[4]:.2f}k vs £28.0k fee (ENBS {_gbp(besp_enbs, signed=True)})"
lbl_kw = {"va": "center", "fontsize": 8.5, "fontweight": "semibold", "zorder": 4}
ax.text(vals[3] + ses[3] + 0.6, 3, out_lbl, color="oxblood", bbox=txt_bg, **lbl_kw)
ax.text(28.8, 4, besp_lbl, color="warning", **lbl_kw)
ax.set(yticks=y, yticklabels=[r[0] for r in rows], xlim=(0, 52))
ax.set_xlabel("Expected value of information (£k, ±1 MCSE)")
ax.invert_yaxis()
ax.grid(axis="x", color="hairline", lw=0.6, alpha=0.8)
ax.grid(axis="y", visible=False)
ax.legend(loc="upper right")
plotting.serif_title("Forecast valuation for operational wind-machine leasing", ax)
plt.show()

# %% [markdown]
# Perfect foresight sets an upper bound of {glue:text}`weather_ops_evpi` ±
# {glue:text}`weather_ops_evpi_se` on any forecast guiding the operational
# choice between `uninsured` and `frost_fans`. Resolving regional temperature
# `station_temp` captures {glue:text}`weather_evppi_st_pct:.1f`% of that
# ceiling at {glue:text}`weather_evppi_st` ± {glue:text}`weather_evppi_st_se`,
# whereas site pooling `basis_error` alone yields
# {glue:text}`weather_evppi_basis` ± {glue:text}`weather_evppi_basis_se`,
# confirming that regional frost severity dominates wind-machine leasing value.
#
# Against quoted fees, the £4.0k sub-seasonal outlook achieves an EVSI of
# {glue:text}`weather_evsi_out` ± {glue:text}`weather_evsi_out_se` and a
# positive ENBS of {glue:text}`weather_enbs_out`, comfortably paying for itself.
# The £28.0k bespoke dynamical and microclimate package lifts EVSI to
# {glue:text}`weather_evsi_besp` ± {glue:text}`weather_evsi_besp_se`, adding
# only {glue:text}`weather_extra_evsi` of decision value for an extra
# {glue:text}`weather_extra_fee` in fees and pushing ENBS to
# {glue:text}`weather_enbs_besp`. Because its fee even exceeds the
# {glue:text}`weather_ops_evpi` perfect-information ceiling, the grower should
# purchase the sub-seasonal outlook and decline the bespoke package.
#
# ## References
#
# ```{bibliography}
# :keyprefix: weather-
# :filter: docname in docnames
# ```
