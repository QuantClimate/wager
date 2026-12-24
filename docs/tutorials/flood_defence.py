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
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
logging.getLogger("jax").setLevel(logging.WARNING)

# %% [markdown]
# # Coastal Flood Defence Sizing
#
# Choosing the crest height of a coastal seawall is one of the founding
# applications of quantitative decision analysis under uncertainty, formulated
# after the 1953 North Sea flood by {cite:t}`flood-vandantzig1956economic`.
# Building too low exposes coastal infrastructure to catastrophic overtopping
# damages, whereas building too high locks public capital into concrete that
# may never be tested. Because tide-gauge records span only a few decades,
# epistemic uncertainty about the upper tail of storm surges interacts directly
# with aleatoric weather variability over a multi-decade design life.
#
# Consider a port authority choosing a seawall crest height between 4.6 m and
# 6.1 m for a 50-year design horizon. Its operational mandate is to minimise
# expected 50-year total cost subject to a statutory 5% ceiling on the
# probability of catastrophic flood loss, and to determine whether funding a
# regional storm-surge study before construction pays for itself. Using 65
# years of annual maximum sea levels from Port Pirie, South Australia,
# published by {cite:t}`flood-coles2001introduction`, we specify a Bayesian
# Generalised Extreme Value model in NumPyro, sample its posterior with NUTS,
# and apply two focused `wager` workflows: constrained expected-loss sizing
# via `Decision.solve` with `Constraint` and `ThresholdProbability`, and
# pre-construction study valuation via `evpi`, `evppi`, and `evsi`.
#
# ## Tide-gauge record and Bayesian extreme-value model
#
# The Port Pirie record comprises 65 annual maximum sea levels in metres above
# chart datum from 1923 to 1987, ranging from 3.57 m to 4.69 m. We model annual
# maxima $Y_t$ with a Generalised Extreme Value distribution
# $\text{GEV}(\mu, \sigma, \xi)$ using weakly informative normal priors centred
# at $\mu \sim \mathcal{N}(4.0, 1.0^2)$,
# $\log\sigma \sim \mathcal{N}(\log 0.25, 0.5^2)$, and
# $\xi \sim \mathcal{N}(0.0, 0.25^2)$. Mapping `shape` smoothly onto the exact
# GEV support $1 + \xi(Y_t - \mu)/\sigma > 0$ with a Taylor expansion around
# $\xi = 0$ removes hard likelihood boundaries so NUTS samples cleanly without
# divergences.
#
# Four chains of 1,000 warmup and 1,000 sampling draws are run with vectorised
# NUTS in double precision. By max-stability of the GEV family, the 50-year
# maximum sea level $M_{50}$ satisfies
# $M_{50} = \mu + (\sigma / \xi)\{(E / 50)^{-\xi} - 1\}$ for $E \sim \text{Exp}(1)$,
# combining parameter uncertainty with future surge randomness. Epistemic
# uncertainty over total port-town inundation severity `damage_cost` in
# millions of Australian dollars, written AUD m, follows a log-normal
# distribution with median AUD 150m and log-scale standard deviation 0.30. The
# resulting `xarray.Dataset` is cached on disk and reloaded unless
# `WAGER_REFIT=1` is set.

# %%
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import xarray as xr
from myst_nb import glue
from numpyro.infer import MCMC, NUTS, init_to_median
from qc_core import plotting
from scipy.stats import gaussian_kde

import wager

jax.config.update("jax_enable_x64", True)
plotting.use_ledger_style()

# Port Pirie, South Australia annual maximum sea levels in metres, 1923-1987
# Source: Coles (2001), An Introduction to Statistical Modeling of Extreme Values
PORT_PIRIE_YEARS = np.arange(1923, 1988)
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


def _resolve_cache_path(filename: str) -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parent / "data" / filename
    for base in (Path("docs/tutorials"), Path("tutorials"), Path(".")):
        if (base / "data" / filename).exists():
            return base / "data" / filename
    return Path("data") / filename


CACHE_PATH = _resolve_cache_path("flood_defence_posterior.nc")


def _sample_gev(
    mu: np.ndarray, sigma: np.ndarray, xi: np.ndarray, scaled_exp: np.ndarray
) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            np.abs(xi) < 1e-7,
            mu - sigma * np.log(scaled_exp),
            mu + (sigma / xi) * (np.power(scaled_exp, -xi) - 1.0),
        )


def gev_model(levels: jax.Array) -> None:
    mu = numpyro.sample("location", dist.Normal(4.0, 1.0))
    log_sigma = numpyro.sample("log_scale", dist.Normal(jnp.log(0.25), 0.5))
    scale = numpyro.deterministic("scale", jnp.exp(log_sigma))

    xi_low = -scale / jnp.maximum(jnp.max(levels) - mu, 1e-6)
    xi_high = scale / jnp.maximum(mu - jnp.min(levels), 1e-6)
    xi = numpyro.sample(
        "shape",
        dist.ImproperUniform(dist.constraints.interval(xi_low, xi_high), (), ()),
    )
    numpyro.factor("shape_prior", dist.Normal(0.0, 0.25).log_prob(xi))

    z = (levels - mu) / scale
    is_small = jnp.abs(xi) < 1e-4
    safe_xi = jnp.where(is_small, 1.0, xi)
    log_t_over_xi = jnp.where(
        is_small,
        z * (1.0 - 0.5 * xi * z + (xi * z) ** 2 / 3.0 - 0.25 * (xi * z) ** 3),
        jnp.log1p(safe_xi * z) / safe_xi,
    )
    log_lik = -log_sigma - (1.0 + xi) * log_t_over_xi - jnp.exp(-log_t_over_xi)
    numpyro.factor("obs", jnp.sum(log_lik))


def fit_port_pirie_gev(levels: np.ndarray) -> xr.Dataset:
    n_chains, n_draws, horizon_years = 4, 1000, 50
    mcmc = MCMC(
        NUTS(gev_model, init_strategy=init_to_median()),
        num_warmup=1000,
        num_samples=n_draws,
        num_chains=n_chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    mcmc.run(jax.random.key(2026), jnp.asarray(levels))
    samples = mcmc.get_samples(group_by_chain=True)
    mu = np.asarray(samples["location"], dtype=np.float64)
    sigma = np.asarray(samples["scale"], dtype=np.float64)
    xi = np.asarray(samples["shape"], dtype=np.float64)

    rng = np.random.default_rng(2026)
    unit_exp = rng.exponential(scale=1.0, size=(n_chains, n_draws))
    peak_level = _sample_gev(mu, sigma, xi, unit_exp / horizon_years)
    damage_cost = rng.lognormal(np.log(150.0), 0.30, size=(n_chains, n_draws))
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
def _glue(**values: float) -> None:
    for name, val in values.items():
        glue(f"flood_{name}", float(val), display=False)


_glue(
    mu_mean=posterior["location"].mean(),
    mu_sd=posterior["location"].std(),
    sigma_mean=posterior["scale"].mean(),
    sigma_sd=posterior["scale"].std(),
    xi_mean=posterior["shape"].mean(),
    xi_sd=posterior["shape"].std(),
    xi_pos_pct=100.0 * (posterior["shape"] > 0.0).mean(),
    peak_mean=posterior["peak_level"].mean(),
    peak_q95=posterior["peak_level"].quantile(0.95),
)

# %% [markdown]
# The NUTS posterior centres at $\mu =$ {glue:text}`flood_mu_mean:.3f` ±
# {glue:text}`flood_mu_sd:.3f` m, $\sigma =$ {glue:text}`flood_sigma_mean:.3f` ±
# {glue:text}`flood_sigma_sd:.3f` m, and $\xi =$ {glue:text}`flood_xi_mean:.3f` ±
# {glue:text}`flood_xi_sd:.3f`. Although the posterior mean of $\xi$ sits
# slightly below zero, {glue:text}`flood_xi_pos_pct:.1f`% of posterior draws
# fall in the heavy-tailed $\xi > 0$ region. As a result, while the expected
# 50-year maximum sea level is {glue:text}`flood_peak_mean:.2f` m, its 95th
# percentile reaches {glue:text}`flood_peak_q95:.2f` m.
#
# ## Constrained seawall sizing under a statutory safety ceiling
#
# We wrap the cached `xarray.Dataset` via `wager.Belief.from_dataset`, preserving its
# `("chain", "draw")` sampling structure for split-chain effective sample size,
# written ESS, and Monte Carlo standard error, written MCSE, following
# {cite:t}`flood-vehtari2021rank`. The authority evaluates six discrete crest
# heights from 4.6 m to 6.1 m in 0.3 m steps. Capital expenditure rises
# convexly above a 4.4 m baseline embankment as
# $C(h) = 6 + 12(h - 4.4) + 10(h - 4.4)^2$ in AUD m, from AUD 8.80m at 4.6 m to
# AUD 55.30m at 6.1 m. Whenever $M_{50}$ exceeds $h$, overtopping triggers an
# immediate breach shock of 40% of `damage_cost` plus depth-dependent
# inundation scaling to full asset loss with characteristic depth 0.4 m.
# Passing `loss=defence_loss` sets the decision sense to `minimise` in positive
# AUD m.
#
# Because even the tallest candidate embankment costs AUD 55.30m to build,
# total 50-year loss exceeds AUD 65m only when an overtopping breach occurs.
# Under `loss=` framing, `wager.ThresholdProbability(threshold=65.0)` evaluates
# $\mathbb{P}(\text{loss} > 65)$, and `wager.Constraint(..., upper=0.05)`
# enforces the statutory 5% ceiling over 50 years, roughly a 1-in-1,000-year
# annual standard. We also solve the unconstrained problem to price the exact
# compliance premium.

# %%
belief = wager.Belief.from_dataset(posterior)
crest_heights = [4.6, 4.9, 5.2, 5.5, 5.8, 6.1]


def defence_loss(height: float, draws: xr.Dataset) -> xr.DataArray:
    capex = 6.0 + 12.0 * (height - 4.4) + 10.0 * (height - 4.4) ** 2
    excess = np.maximum(draws["peak_level"] - height, 0.0)
    damage_frac = xr.where(
        draws["peak_level"] > height,
        0.40 + 0.60 * (1.0 - np.exp(-excess / 0.4)),
        0.0,
    )
    return capex + draws["damage_cost"] * damage_frac


decision = wager.Decision(belief, actions=crest_heights, loss=defence_loss)
ev_unconstrained = decision.solve(wager.ExpectedValue())
catastrophic_loss = wager.ThresholdProbability(threshold=65.0)
catastrophic_prob = decision.solve(catastrophic_loss)
catastrophic_prob

# %%
safety_standard = wager.Constraint(catastrophic_loss, upper=0.05)
ev_constrained = decision.solve(wager.ExpectedValue(), constraints=[safety_standard])
ev_constrained

# %% tags=["remove-input"]
ev_tbl, cat_tbl = ev_unconstrained.table, catastrophic_prob.table
ev_best, ev_best_score = (
    float(ev_unconstrained.best_action),
    float(ev_unconstrained.best_score),
)
const_best, const_score = (
    float(ev_constrained.best_action),
    float(ev_constrained.best_score),
)

_glue(
    ev_best=ev_best,
    ev_best_score=ev_best_score,
    ev_best_se=ev_tbl["mc_se"].sel(action=ev_best),
    const_best=const_best,
    const_score=const_score,
    const_se=ev_constrained.table["mc_se"].sel(action=const_best),
    const_ess=ev_constrained.table["ess"].sel(action=const_best),
    p_cat_ev=100.0 * cat_tbl["score"].sel(action=ev_best),
    p_cat_const=100.0 * cat_tbl["score"].sel(action=const_best),
    compliance_premium=const_score - ev_best_score,
)

# %% [markdown]
# Without the safety constraint, `ExpectedValue()` selects
# {glue:text}`flood_ev_best:.1f` m at an expected 50-year loss of
# AUD {glue:text}`flood_ev_best_score:.2f`m ±
# AUD {glue:text}`flood_ev_best_se:.2f`m, but leaves a
# {glue:text}`flood_p_cat_ev:.1f`% chance of catastrophic loss exceeding
# AUD 65m. Enforcing the 5% ceiling eliminates 4.6 m, 4.9 m, and
# {glue:text}`flood_ev_best:.1f` m, lifting the optimal action to
# {glue:text}`flood_const_best:.1f` m at AUD {glue:text}`flood_const_score:.2f`m ±
# AUD {glue:text}`flood_const_se:.2f`m with a split-chain ESS of
# {glue:text}`flood_const_ess:.0f`. Catastrophic-loss probability drops to
# {glue:text}`flood_p_cat_const:.1f`%, pricing statutory compliance at
# AUD {glue:text}`flood_compliance_premium:.2f`m.

# %%
fig, (ax_obs, ax_pred) = plt.subplots(1, 2, figsize=(9.2, 3.4))

ax_obs.plot(
    PORT_PIRIE_YEARS, PORT_PIRIE_LEVELS, color="muted", lw=0.9, alpha=0.6, zorder=2
)
ax_obs.scatter(PORT_PIRIE_YEARS, PORT_PIRIE_LEVELS, color="ink", s=16, zorder=3)
max_idx = int(np.argmax(PORT_PIRIE_LEVELS))
ax_obs.axhline(PORT_PIRIE_LEVELS[max_idx], color="hairline", ls="--", lw=1.0, zorder=1)
ax_obs.text(
    PORT_PIRIE_YEARS[max_idx] + 8,
    PORT_PIRIE_LEVELS[max_idx] - 0.03,
    f"{PORT_PIRIE_YEARS[max_idx]} peak: {PORT_PIRIE_LEVELS[max_idx]:.2f} m",
    fontsize=8.0,
    color="muted",
    va="center",
)
ax_obs.set(xlabel="Year", ylabel="Annual maximum sea level (m)", ylim=(3.45, 4.85))
plotting.serif_title("Port Pirie annual maxima (1923-1987)", ax_obs)

grid = np.linspace(4.1, 6.45, 400)
density = gaussian_kde(posterior["peak_level"].values.ravel())(grid)
ax_pred.fill_between(grid, density, 0.0, color="oxblood_wash", lw=0, zorder=1)
ax_pred.plot(grid, density, color="oxblood", lw=1.8, zorder=3)
ax_pred.axhline(0.0, color="hairline", lw=1.0, zorder=2)
ax_pred.axvline(
    ev_best, color="warning", ls="--", lw=1.5, label=f"Unconstrained ({ev_best:.1f} m)"
)
ax_pred.axvline(
    const_best, color="ink", ls="-", lw=1.7, label=f"Compliant ({const_best:.1f} m)"
)
ax_pred.set(
    xlim=(4.1, 6.45),
    ylim=(0.0, None),
    xlabel="50-year maximum sea level (m)",
    yticks=[],
)
ax_pred.spines["left"].set_visible(False)
ax_pred.grid(False)
ax_pred.legend(loc="upper right")
plotting.serif_title("50-year surge predictive density", ax_pred)
plt.show()

# %% [markdown]
# Although the predictive bulk sits below 5.0 m, posterior weight on positive
# GEV shape values pulls a long right tail past 5.5 m. Plotting expected total
# loss alongside catastrophic-loss probability across all six candidate heights
# shows where the 5% ceiling binds.

# %%
scores, mc_se = ev_tbl["score"].values, ev_tbl["mc_se"].values
p_cat, feasible = 100.0 * cat_tbl["score"].values, cat_tbl["score"].values <= 0.05

fig, (ax_loss, ax_prob) = plt.subplots(1, 2, figsize=(9.2, 3.5), sharex=True)
ax_loss.plot(crest_heights, scores, color="hairline", lw=1.5, zorder=1)

bar_colors = [
    "oxblood" if h == const_best else ("ink" if ok else "muted")
    for h, ok in zip(crest_heights, feasible, strict=True)
]
groups = [
    (~feasible, "muted", "Infeasible (> 5%)", 5.5),
    (
        feasible & (np.array(crest_heights) != const_best),
        "ink",
        "Feasible (within 5%)",
        5.5,
    ),
    (np.array(crest_heights) == const_best, "oxblood", "Optimal compliant", 6.8),
]
for mask, col, lbl, ms in groups:
    ax_loss.errorbar(
        np.asarray(crest_heights)[mask],
        scores[mask],
        yerr=2.0 * mc_se[mask],
        fmt="o",
        color=col,
        ecolor=col,
        elinewidth=1.4,
        capsize=3.5,
        markersize=ms,
        label=lbl,
        zorder=3,
    )

ax_loss.set(
    xticks=crest_heights,
    xlabel="Seawall crest height (m)",
    ylabel="Expected 50-year loss (AUD m)",
    ylim=(20.0, 82.0),
)
ax_loss.legend(loc="upper right")
plotting.serif_title("Expected 50-year loss (±2 MCSE)", ax_loss)

ax_prob.bar(crest_heights, p_cat, width=0.18, color=bar_colors, zorder=3)
ax_prob.axhline(5.0, color="warning", ls="--", lw=1.4, zorder=2)
ax_prob.text(6.18, 8.2, "5% ceiling", color="warning", fontsize=8.5, ha="right")
for h, prob in zip(crest_heights, p_cat, strict=True):
    ax_prob.text(
        h,
        prob + 1.0,
        f"{prob:.1f}%",
        color="body",
        fontsize=8.0,
        ha="center",
        va="bottom",
        bbox={"facecolor": "paper", "edgecolor": "none", "pad": 0.6},
        zorder=4,
    )
ax_prob.set(
    xticks=crest_heights,
    xlabel="Seawall crest height (m)",
    ylabel="Catastrophic-loss probability (%)",
    ylim=(0.0, max(p_cat) * 1.15),
)
plotting.serif_title("Catastrophic-loss probability (loss > AUD 65m)", ax_prob)
plt.show()

# %% [markdown]
# ## Pre-construction monitoring valuation
#
# Before pouring concrete, the port authority can commission regional
# storm-surge research to narrow uncertainty. Here `evpi`, `evppi`, and `evsi`
# evaluate the unconstrained expected-loss decision against the
# {glue:text}`flood_ev_best:.1f` m baseline of
# AUD {glue:text}`flood_ev_best_score:.2f`m, leaving the statutory 5% ceiling
# as a separate feasibility check. Following {cite:t}`flood-raiffa1961applied`,
# `Decision.evpi` establishes the monetary ceiling for complete foresight.
# Because EVPI bundles irreducible future storm-surge randomness with reducible
# parameter uncertainty, we next isolate which belief parameters govern the
# choice of seawall height using cross-fitted EVPPI following
# {cite:t}`flood-strong2014estimating` across
# `["location", "scale", "shape"]`, `"shape"` alone, and `"damage_cost"`.

# %%
evpi_result = decision.evpi()
evpi_result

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
_glue(
    evpi_val=evpi_result.value,
    evpi_se=evpi_result.mc_se,
    evpi_perf=evpi_result.perfect_info_score,
    evppi_haz=evppi_hazard.value,
    evppi_haz_se=evppi_hazard.mc_se,
    evppi_shp=evppi_shape.value,
    evppi_shp_se=evppi_shape.mc_se,
    evppi_dmg=evppi_damage.value,
    evppi_dmg_se=evppi_damage.mc_se,
    shape_share_pct=100.0 * evppi_shape.value / evppi_hazard.value,
)

# %% [markdown]
# Complete foresight would cut expected loss from
# AUD {glue:text}`flood_ev_best_score:.2f`m to
# AUD {glue:text}`flood_evpi_perf:.2f`m, setting EVPI at
# AUD {glue:text}`flood_evpi_val:.2f`m ± AUD {glue:text}`flood_evpi_se:.2f`m.
# Resolving all three GEV hazard parameters is worth
# AUD {glue:text}`flood_evppi_haz:.2f`m ± AUD {glue:text}`flood_evppi_haz_se:.2f`m,
# and learning `shape` alone accounts for
# AUD {glue:text}`flood_evppi_shp:.2f`m ± AUD {glue:text}`flood_evppi_shp_se:.2f`m,
# or {glue:text}`flood_shape_share_pct:.0f`% of the entire hazard value. By
# contrast, resolving `damage_cost` yields
# AUD {glue:text}`flood_evppi_dmg:.2f`m ± AUD {glue:text}`flood_evppi_dmg_se:.2f`m,
# statistically indistinguishable from zero, showing that cross-fitting avoids
# upward overfitting bias when a parameter rarely alters the optimal action.
# Pre-construction research should therefore target extreme surge tail shape
# rather than additional property-valuation surveys.
#
# We evaluate two concrete study proposals via regression-based EVSI following
# {cite:t}`flood-strong2015estimating`. Both pool independent equivalent
# station-years of extreme sea-level records from regional reanalysis and
# neighbouring Spencer Gulf gauges, summarised by their first two L-moments and
# L-skewness following {cite:t}`flood-hosking1990lmoments`. The compact
# regional reanalysis pools 150 station-years at a cost of AUD 0.60m, whereas
# the full-basin monitoring and palaeo-flood programme delivers 400 equivalent
# station-years at a cost of AUD 3.50m.


# %%
def make_regional_surge_study(n_station_years: int):
    def simulate_lmoments(ds: xr.Dataset, gen: np.random.Generator) -> np.ndarray:
        unit_exp = gen.exponential(1.0, size=(*ds["location"].shape, n_station_years))
        obs = _sample_gev(
            ds["location"].values[..., None],
            ds["scale"].values[..., None],
            ds["shape"].values[..., None],
            unit_exp,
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
        return np.stack([b0, l2, l3 / np.maximum(l2, 1e-9)], axis=-1)

    return simulate_lmoments


study_regional = decision.evsi(
    simulate=make_regional_surge_study(150), seed=42, cost=0.60
)
study_regional

# %%
study_basin = decision.evsi(simulate=make_regional_surge_study(400), seed=42, cost=3.50)
study_basin

# %% tags=["remove-input"]
_glue(
    evsi_reg=study_regional.value,
    evsi_reg_se=study_regional.mc_se,
    enbs_reg=study_regional.net_benefit or 0.0,
    evsi_bas=study_basin.value,
    evsi_bas_se=study_basin.mc_se,
    enbs_bas=study_basin.net_benefit or 0.0,
    marginal_gain=study_basin.value - study_regional.value,
)

# %%
voi_items = [
    ("Perfect information (EVPI)", evpi_result.value, evpi_result.mc_se, "ink"),
    ("GEV hazard parameters (EVPPI)", evppi_hazard.value, evppi_hazard.mc_se, "ink"),
    ("Tail shape only (EVPPI)", evppi_shape.value, evppi_shape.mc_se, "muted"),
    (
        "Regional reanalysis: 150 yr (EVSI)",
        study_regional.value,
        study_regional.mc_se,
        "oxblood",
    ),
    ("Basin programme: 400 yr (EVSI)", study_basin.value, study_basin.mc_se, "muted"),
]
labels, vals, ses, cols = zip(*voi_items, strict=True)
y_pos = np.arange(len(voi_items))

fig, ax = plt.subplots(figsize=(8.0, 3.6))
ax.barh(
    y_pos,
    vals,
    height=0.52,
    color=cols,
    xerr=[2.0 * s for s in ses],
    error_kw={"ecolor": "body", "elinewidth": 1.2, "capsize": 3.0},
    zorder=3,
)
for idx in (0, 1, 2):
    ax.text(
        vals[idx] + 2.0 * ses[idx] + 0.35,
        idx,
        f"AUD {vals[idx]:.2f}m",
        color="body",
        fontsize=8.3,
        va="center",
    )

ax.scatter(
    [0.60, 3.50],
    [3, 4],
    marker="D",
    s=42,
    color="warning",
    edgecolors="paper",
    linewidths=0.9,
    zorder=5,
    label="Study cost",
)
for idx, cost, res in ((3, 0.60, study_regional), (4, 3.50, study_basin)):
    enbs = float(res.net_benefit or 0.0)
    anchor = max(vals[idx] + 2.0 * ses[idx], cost) + 0.35
    sign = "+" if enbs >= 0.0 else "-"
    ax.text(
        anchor,
        idx,
        f"AUD {vals[idx]:.2f}m  |  ENBS {sign}AUD {abs(enbs):.2f}m",
        color="oxblood" if enbs >= 0.0 else "warning",
        fontsize=8.3,
        fontweight="semibold",
        va="center",
    )

ax.set(xlim=(0.0, 18.2), xlabel="Value of Information (AUD m, ±2 MCSE)")
ax.set_yticks(y_pos, labels)
ax.invert_yaxis()
ax.grid(False)
ax.grid(True, axis="x", color="hairline", lw=0.6)
ax.legend(loc="lower right")
plotting.serif_title("Pre-construction Value of Information and study costs", ax)
plt.show()

# %% [markdown]
# The compact regional reanalysis costing AUD 0.60m delivers an EVSI of
# AUD {glue:text}`flood_evsi_reg:.2f`m ± AUD {glue:text}`flood_evsi_reg_se:.2f`m
# and a positive ENBS of AUD {glue:text}`flood_enbs_reg:.2f`m, paying for
# itself before finalising the seawall height. Expanding to the 400
# station-year basin programme raises EVSI to
# AUD {glue:text}`flood_evsi_bas:.2f`m ± AUD {glue:text}`flood_evsi_bas_se:.2f`m,
# approaching the AUD {glue:text}`flood_evppi_haz:.2f`m hazard EVPPI ceiling,
# yet pushes ENBS to AUD {glue:text}`flood_enbs_bas:.2f`m because the
# additional AUD 2.90m spend buys only AUD {glue:text}`flood_marginal_gain:.2f`m
# in extra decision value.
#
# ## References
#
# ```{bibliography}
# :keyprefix: flood-
# :filter: docname in docnames
# ```
