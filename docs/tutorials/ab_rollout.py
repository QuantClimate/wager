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

warnings.filterwarnings("ignore", category=UserWarning, module="pytensor")
for _logger in ("pymc", "pytensor", "matplotlib.font_manager"):
    logging.getLogger(_logger).setLevel(logging.ERROR)

# %% [markdown]
# # A/B Feature Rollout and Experiment Sizing
#
# Product teams routinely treat an online controlled experiment as a binary
# hypothesis test: ship to every user when the two-sided $p$-value falls below
# 0.05, and discard the feature otherwise. As {cite:t}`ab-kohavi2020trustworthy`
# and {cite:t}`ab-feit2019test` emphasise, significance against zero lift does
# not settle the operational decision. Shipping a checkout redesign incurs
# fixed migration costs and ongoing support load, intermediate traffic
# exposures sit between holding back and full launch, and extending the test
# trades delayed revenue against sharper conversion estimates.
#
# Consider a subscription product team that has just completed a one-week,
# 10,000-visitor checkout A/B pilot showing a borderline statistically
# significant lift at $p = 0.045$. Two linked operational questions follow:
# which rollout action maximises expected quarterly net payoff under a
# mandatory 85% break-even standard if forced to launch today, and how many
# additional weeks of testing are worth paying for before launching. We specify
# and sample the joint Bayesian model in PyMC using four-chain NUTS, ingest the
# posterior `DataTree` into `wager`, solve the constrained launch decision, and
# size the experiment extension with Value of Information.
#
# ## Pilot data and Bayesian model
#
# The product receives 10,000 checkout visitors per week, or 130,000 over a
# 13-week quarter. In the one-week 50/50 pilot, control records 210 paid
# conversions out of 5,000 visitors and the redesigned single-page variant
# records 252 out of 5,000. Finance supplies log-normal net contribution margin
# observations in pounds from 24 recent annual subscriber cohorts, and platform
# engineering provides quarterly post-launch operations costs in thousands of
# pounds from 8 prior billing migrations.
#
# We specify the joint model declaratively in PyMC. Control log-odds $\alpha$
# is centred at 4.4%, while log-odds treatment effect
# $\tau \sim \mathcal{N}(0, 0.25^2)$ carries a zero-centred sceptical prior
# reflecting historical experience that most checkout edits yield modest
# relative effects. Deterministic nodes `p_control` and `p_variant` feed
# Binomial likelihoods for the pilot counts, while `lift` tracks the
# probability-scale difference. Cohort margin follows a log-normal likelihood
# whose posterior mean $\exp(\mu_m + \tfrac{1}{2}\sigma_m^2)$ defines expected
# revenue per converted subscriber `margin`. For post-launch operations, we
# estimate log-location $\mu_{\text{ops}}$ from the 8 past migrations with
# known dispersion $\sigma_{\text{ops}} = 0.22$ and place the single-migration
# predictive draw `ops_cost` directly inside the model so release-level
# variability enters the posterior natively. The model block always executes,
# while `pm.sample` is cached to NetCDF and re-runs whenever `WAGER_REFIT=1`
# is set. Ingesting via `wager.Belief.from_datatree` preserves the
# `("chain", "draw")` sampling structure needed for chain-aware diagnostics
# following {cite:t}`ab-vehtari2021rank`.

# %%
import os
from pathlib import Path

import arviz_stats as azs
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import xarray as xr
from myst_nb import glue
from qc_core import plotting
from scipy.special import logit
from scipy.stats import gaussian_kde, norm

import wager

plotting.use_ledger_style()

N_CONTROL, K_CONTROL = 5_000, 210
N_VARIANT, K_VARIANT = 5_000, 252
HISTORICAL_MARGINS = np.exp(
    np.random.default_rng(107).normal(np.log(145.0), 0.38, size=24)
)
PAST_OPS_K = np.array([15.4, 21.8, 24.5, 17.9, 28.2, 19.6, 23.1, 16.5])
OPS_LOG_SD = 0.22
POSTERIOR_VARS = ("p_control", "p_variant", "lift", "margin", "ops_cost")

with pm.Model() as checkout_model:
    alpha = pm.Normal("alpha", mu=float(logit(0.044)), sigma=0.5)
    tau = pm.Normal("tau", mu=0.0, sigma=0.25)
    p_control = pm.Deterministic("p_control", pm.math.sigmoid(alpha))
    p_variant = pm.Deterministic("p_variant", pm.math.sigmoid(alpha + tau))
    lift = pm.Deterministic("lift", p_variant - p_control)
    pm.Binomial("control_conversions", n=N_CONTROL, p=p_control, observed=K_CONTROL)
    pm.Binomial("variant_conversions", n=N_VARIANT, p=p_variant, observed=K_VARIANT)

    mu_margin = pm.Normal("mu_margin", mu=np.log(140.0), sigma=0.35)
    sigma_margin = pm.LogNormal("sigma_margin", mu=np.log(0.35), sigma=0.35)
    pm.LogNormal(
        "historical_margins",
        mu=mu_margin,
        sigma=sigma_margin,
        observed=HISTORICAL_MARGINS,
    )
    margin = pm.Deterministic("margin", pm.math.exp(mu_margin + 0.5 * sigma_margin**2))

    log_mu_ops = pm.Normal("log_mu_ops", mu=np.log(20.0), sigma=0.35)
    pm.LogNormal("past_ops_cost", mu=log_mu_ops, sigma=OPS_LOG_SD, observed=PAST_OPS_K)
    ops_cost = pm.LogNormal("ops_cost", mu=log_mu_ops, sigma=OPS_LOG_SD)


def _resolve_cache_path(filename: str) -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parent / "data" / filename
    for base in (Path("docs/tutorials"), Path("tutorials"), Path(".")):
        if (base / "data" / filename).exists():
            return base / "data" / filename
    return Path("data") / filename


CACHE_PATH = _resolve_cache_path("ab_rollout_posterior.nc")
if CACHE_PATH.exists() and os.environ.get("WAGER_REFIT") != "1":
    with xr.open_dataset(CACHE_PATH, engine="scipy") as ds:
        idata = xr.DataTree.from_dict({"posterior": ds.load()})
else:
    idata = pm.sample(
        draws=1_000,
        tune=1_000,
        chains=4,
        cores=1,
        random_seed=2026,
        progressbar=False,
        model=checkout_model,
    )
    post = idata["posterior"]
    cached = xr.Dataset(
        {v: (("chain", "draw"), post[v].values) for v in POSTERIOR_VARS},
        coords={
            "chain": np.arange(post.sizes["chain"], dtype=np.int32),
            "draw": np.arange(post.sizes["draw"], dtype=np.int32),
        },
        attrs={"divergences": int(idata["sample_stats"]["diverging"].sum())},
    )
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cached.to_netcdf(CACHE_PATH, engine="scipy")

belief = wager.Belief.from_datatree(idata, group="posterior", vars=POSTERIOR_VARS)


# %% tags=["remove-input"]
def _fmt_gbp_k(val: float) -> str:
    return f"-£{abs(val):.2f}k" if round(val, 2) < 0 else f"£{abs(val):.2f}k"


def _glue(**values: float | str) -> None:
    for key, val in values.items():
        glue(key, val, display=False)


posterior = belief.dataset
divergences = (
    int(idata["sample_stats"]["diverging"].sum())
    if "sample_stats" in idata.children
    else int(idata["posterior"].attrs["divergences"])
)
max_rhat = max(float(azs.rhat(posterior)[v]) for v in POSTERIOR_VARS)
min_ess = min(float(azs.ess(posterior, method="bulk")[v]) for v in POSTERIOR_VARS)
assert divergences == 0
assert max_rhat <= 1.005
assert min_ess > 1_000

p_pool = (K_CONTROL + K_VARIANT) / (N_CONTROL + N_VARIANT)
raw_lift = K_VARIANT / N_VARIANT - K_CONTROL / N_CONTROL
z_stat = raw_lift / float(
    np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / N_CONTROL + 1.0 / N_VARIANT))
)
_glue(
    ab_raw_lift_pp=100.0 * raw_lift,
    ab_z_stat=z_stat,
    ab_p_value=float(2.0 * norm.sf(abs(z_stat))),
    ab_max_rhat=max_rhat,
    ab_min_ess=min_ess,
    ab_lift_mean_pp=100.0 * float(posterior["lift"].mean()),
    ab_lift_sd_pp=100.0 * float(posterior["lift"].std()),
    ab_prob_pos_lift=100.0 * float((posterior["lift"] > 0.0).mean()),
    ab_margin_mean=float(posterior["margin"].mean()),
    ab_margin_sd=float(posterior["margin"].std()),
    ab_ops_mean=float(posterior["ops_cost"].mean()),
    ab_ops_sd=float(posterior["ops_cost"].std()),
)

# %% [markdown]
# A two-proportion $z$-test on the raw lift of +{glue:text}`ab_raw_lift_pp:.2f`
# percentage points yields a $z$-statistic of {glue:text}`ab_z_stat:.2f` and a
# two-sided $p$-value of {glue:text}`ab_p_value:.4f`, clearing 0.05 and nudging
# a naive rule straight into full launch. The PyMC posterior is more measured.
# Across four chains with zero divergences, a maximum rank-normalised $\hat{R}$
# of {glue:text}`ab_max_rhat:.4f`, and a minimum bulk ESS of
# {glue:text}`ab_min_ess:,.0f`, the sceptical prior shrinks mean conversion lift
# to +{glue:text}`ab_lift_mean_pp:.2f` percentage points with standard deviation
# {glue:text}`ab_lift_sd_pp:.2f` percentage points and a
# {glue:text}`ab_prob_pos_lift:.1f`% posterior probability of positive lift.
# Net contribution margin averages £{glue:text}`ab_margin_mean:.2f` with
# standard deviation £{glue:text}`ab_margin_sd:.2f`, and single-migration
# quarterly operations cost averages £{glue:text}`ab_ops_mean:.2f`k with
# standard deviation £{glue:text}`ab_ops_sd:.2f`k.
#
# ## Launching today under a break-even constraint
#
# Rather than treating deployment as all-or-nothing, the team evaluates four
# discrete actions measured by net quarterly payoff in thousands of pounds over
# 130,000 visitors. Selecting `keep_control` leaves the checkout untouched at
# zero payoff. Launching `web_canary` routes 30% of self-serve web traffic
# through the new flow at £12k fixed cost and 15% of full operations cost.
# Expanding to `staged_60pct` covers 60% of web and mobile traffic at £40k
# fixed cost and 50% of operations cost. Committing to `full_rollout` migrates
# 100% of volume, including enterprise billing webhooks, at £84k fixed cost and
# 100% of operations cost.
#
# Product leadership mandates at least an 85% posterior probability of breaking
# even over the quarter. We inspect each action's break-even probability with
# `ThresholdProbability(threshold=0.0)` and then maximise `ExpectedValue()`
# subject to `Constraint(ThresholdProbability(threshold=0.0), lower=0.85)`.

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
    gross_k = exposure * QUARTERLY_VISITORS * draws["lift"] * draws["margin"] / 1_000.0
    return gross_k - fixed_cost_k - ops_share * draws["ops_cost"]


rollout = wager.Decision(
    belief, actions=list(ACTION_SPECS.keys()), payoff=quarterly_payoff
)
breakeven_prob = rollout.solve(wager.ThresholdProbability(threshold=0.0))
breakeven_prob

# %%
breakeven_standard = wager.Constraint(
    wager.ThresholdProbability(threshold=0.0), lower=0.85
)
constrained_ev = rollout.solve(wager.ExpectedValue(), constraints=[breakeven_standard])
constrained_ev

# %% tags=["remove-input"]
assert constrained_ev.best_action == "web_canary"
be_scores, con_t = breakeven_prob.table["score"], constrained_ev.table
_glue(
    ab_p_be_canary=100.0 * float(be_scores.sel(action="web_canary")),
    ab_p_be_staged=100.0 * float(be_scores.sel(action="staged_60pct")),
    ab_p_be_full=100.0 * float(be_scores.sel(action="full_rollout")),
    ab_ev_full=float(con_t["expected"].sel(action="full_rollout")),
    ab_ev_full_se=float(con_t["mc_se"].sel(action="full_rollout")),
    ab_ev_full_pbest=100.0 * float(con_t["prob_best"].sel(action="full_rollout")),
    ab_con_score=constrained_ev.best_score,
    ab_con_se=float(con_t["mc_se"].sel(action="web_canary")),
    ab_con_ess=float(con_t["ess"].sel(action="web_canary")),
    ab_con_cost=float(con_t["diff"].sel(action="full_rollout")),
    ab_con_cost_se=float(con_t["diff_se"].sel(action="full_rollout")),
)

# %%
lift_pp = 100.0 * posterior["lift"].values.ravel()
lift_grid = np.linspace(lift_pp.min() - 0.15, lift_pp.max() + 0.15, 300)
lift_pdf = gaussian_kde(lift_pp)(lift_grid)
lift_lo, lift_med, lift_hi = np.quantile(lift_pp, [0.05, 0.50, 0.95])
prob_pos_lift = 100.0 * float(np.mean(lift_pp > 0.0))

fig, (ax_lift, ax_payoff) = plt.subplots(1, 2, figsize=(10.5, 3.8))
plotting.estimate_plot(
    lift_grid,
    lift_pdf,
    interval=(float(lift_lo), float(lift_hi)),
    median=float(lift_med),
    ax=ax_lift,
)
ax_lift.axvline(0.0, color="muted", linestyle="--", lw=1.1, zorder=3)
ax_lift.text(
    1.35,
    float(lift_pdf.max()) * 0.88,
    f"Median +{lift_med:.2f} pp\nP(lift > 0) = {prob_pos_lift:.1f}%",
    color="ink",
    fontsize=8.5,
    va="top",
)
ax_lift.set(xlabel="Conversion lift (percentage points)")
plotting.serif_title("Posterior conversion lift and 90% interval", ax=ax_lift)

payoff_grid = np.linspace(-130.0, 220.0, 350)
for name, color, ls, lw in (
    ("web_canary", "oxblood", "-", 2.1),
    ("staged_60pct", "muted", "--", 1.5),
    ("full_rollout", "ink", "-", 1.8),
):
    pdf = gaussian_kde(quarterly_payoff(name, posterior).values.ravel())(payoff_grid)
    p_be = 100.0 * float(be_scores.sel(action=name))
    ax_payoff.plot(
        payoff_grid,
        pdf,
        color=color,
        linestyle=ls,
        lw=lw,
        label=f"{name} ({p_be:.1f}% break-even)",
    )
    if name == "full_rollout":
        mask = payoff_grid <= 0.0
        ax_payoff.fill_between(
            payoff_grid[mask], pdf[mask], 0.0, color="warning", alpha=0.22, lw=0
        )

p_loss_full = 100.0 * (1.0 - float(be_scores.sel(action="full_rollout")))
ax_payoff.axvline(0.0, color="muted", linestyle="--", lw=1.1)
ax_payoff.axhline(0.0, color="hairline", lw=1.0)
ax_payoff.annotate(
    f"full_rollout loss mass\n({p_loss_full:.1f}% below £0k)",
    xy=(-52.0, 0.0016),
    xytext=(-126.0, 0.0082),
    color="warning",
    fontsize=8.5,
    arrowprops={"arrowstyle": "->", "color": "warning", "lw": 1.0},
)
ax_payoff.set(ylim=(0.0, None), yticks=[], xlabel="Quarterly net payoff (£k)")
ax_payoff.spines["left"].set_visible(False)
ax_payoff.grid(False)
ax_payoff.legend(frameon=False, loc="upper right", fontsize=8.5)
plotting.serif_title("Quarterly net payoff by rollout action", ax=ax_payoff)
plt.show()

# %% [markdown]
# Although `full_rollout` achieves the highest unconstrained expected payoff at
# £{glue:text}`ab_ev_full:.2f`k ± £{glue:text}`ab_ev_full_se:.2f`k, it is best
# in only {glue:text}`ab_ev_full_pbest:.1f`% of posterior states and breaks
# even in just {glue:text}`ab_p_be_full:.1f`% of states. A naive $p < 0.05$
# rule would commit £84k in fixed migration cost and full operations load
# despite a nearly one-in-three chance of losing money over the quarter,
# visible in the shaded region below £0k.
#
# Only `keep_control` at 100% and `web_canary` at
# {glue:text}`ab_p_be_canary:.1f`% clear the 85% break-even standard, whereas
# `staged_60pct` reaches {glue:text}`ab_p_be_staged:.1f`%. Passing the
# constraint to `Decision.solve` excludes both larger launches while retaining
# their diagnostics, selecting `web_canary` at £{glue:text}`ab_con_score:.2f`k
# ± £{glue:text}`ab_con_se:.2f`k across a split-chain ESS of
# {glue:text}`ab_con_ess:,.0f`. Because every action shares the same posterior
# draws, the paired `diff` column prices that risk discipline directly: holding
# back from `full_rollout` today forfeits £{glue:text}`ab_con_cost:.2f`k ±
# £{glue:text}`ab_con_cost_se:.2f`k in expected quarterly payoff.
#
# ## Sizing an experiment extension via Value of Information
#
# Forfeiting £{glue:text}`ab_con_cost:.2f`k to honour the break-even standard
# raises the second question: how many additional weeks of testing are worth
# paying for before launching. Following {cite:t}`ab-raiffa1961applied`,
# `Decision.evpi`, `Decision.evppi`, and `Decision.evsi` value additional data
# under the unconstrained `ExpectedValue` rule relative to the
# £{glue:text}`ab_ev_full:.2f`k baseline, keeping the immediate-launch
# break-even constraint separate from the post-extension expected-payoff
# valuation. `Decision.evpi` sets an upper bound on resolving all remaining
# uncertainty, and cross-fitted `Decision.evppi` following
# {cite:t}`ab-strong2014estimating` verifies which parameters actually drive
# that value.

# %%
evpi = rollout.evpi()
evppi_conversion = rollout.evppi(["p_control", "p_variant"])
evppi_margin = rollout.evppi("margin")
evppi_ops = rollout.evppi("ops_cost")
evppi_conversion

# %% tags=["remove-input"]
_glue(
    ab_evpi=evpi.value,
    ab_evpi_se=evpi.mc_se,
    ab_evppi_conv=evppi_conversion.value,
    ab_evppi_conv_se=evppi_conversion.mc_se,
    ab_evppi_conv_share=100.0 * evppi_conversion.value / evpi.value,
    ab_evppi_margin_str=_fmt_gbp_k(evppi_margin.value),
    ab_evppi_margin_se=evppi_margin.mc_se,
    ab_evppi_ops_str=_fmt_gbp_k(evppi_ops.value),
    ab_evppi_ops_se=evppi_ops.mc_se,
)

# %% [markdown]
# Eliminating all uncertainty before choosing an action is worth
# £{glue:text}`ab_evpi:.2f`k ± £{glue:text}`ab_evpi_se:.2f`k. Resolving
# `p_control` and `p_variant` alone is worth £{glue:text}`ab_evppi_conv:.2f`k ±
# £{glue:text}`ab_evppi_conv_se:.2f`k, accounting for
# {glue:text}`ab_evppi_conv_share:.1f`% of total EVPI, whereas EVPPI for
# `margin` is {glue:text}`ab_evppi_margin_str` ±
# £{glue:text}`ab_evppi_margin_se:.2f`k and for `ops_cost` is
# {glue:text}`ab_evppi_ops_str` ± £{glue:text}`ab_evppi_ops_se:.2f`k. Neither a
# finance margin audit nor an engineering cost study would move the rollout
# action; almost every pound of value from waiting sits in narrowing conversion
# uncertainty through additional A/B traffic.
#
# Extending the pilot yields finite binomial counts rather than perfect
# knowledge. Using regression-based Expected Value of Sample Information, or
# EVSI, following {cite:t}`ab-strong2015estimating`, we simulate 50/50 checkout
# traffic at 5,000 visitors per group per week conditional on each posterior
# draw. Holding the experiment open costs £4.5k per week in delayed launch
# opportunity cost and maintenance over the ensuing 13-week quarter, in the
# spirit of {cite:t}`ab-feit2019test`. Passing `cost=` to `Decision.evsi`
# evaluates Expected Net Benefit of Sampling, or ENBS, defined as
# $\text{EVSI} - \text{cost}$, across 1-, 2-, 3-, and 4-week extensions.

# %%
WEEKLY_COST_K = 4.5
EXTENSION_WEEKS = (1, 2, 3, 4)


def make_ab_extension(n_per_group: int):
    def simulate_extension(ds: xr.Dataset, gen: np.random.Generator) -> xr.Dataset:
        rate_c = gen.binomial(n_per_group, ds["p_control"].values) / n_per_group
        rate_v = gen.binomial(n_per_group, ds["p_variant"].values) / n_per_group
        return xr.Dataset(
            {
                "rate_diff": (("chain", "draw"), rate_v - rate_c),
                "rate_c": (("chain", "draw"), rate_c),
            }
        )

    return simulate_extension


extensions = {
    w: rollout.evsi(
        simulate=make_ab_extension(5_000 * w), seed=42, cost=w * WEEKLY_COST_K
    )
    for w in EXTENSION_WEEKS
}
best_weeks = max(EXTENSION_WEEKS, key=lambda w: extensions[w].net_benefit or -np.inf)
extensions[best_weeks]

# %% tags=["remove-input"]
assert best_weeks == 1
assert (extensions[1].net_benefit or 0.0) > (extensions[2].net_benefit or 0.0) > 0.0
assert (extensions[4].net_benefit or 0.0) < 0.0
for w in EXTENSION_WEEKS:
    res = extensions[w]
    _glue(
        **{
            f"ab_evsi_{w}w": res.value,
            f"ab_evsi_{w}w_se": res.mc_se,
            f"ab_enbs_{w}w_str": _fmt_gbp_k(res.net_benefit or 0.0),
        }
    )

# %%
weeks_arr = np.array(EXTENSION_WEEKS, dtype=float)
evsi_vals = np.array([extensions[w].value for w in EXTENSION_WEEKS])
evsi_se = np.array([extensions[w].mc_se for w in EXTENSION_WEEKS])
enbs_vals = np.array([extensions[w].net_benefit or 0.0 for w in EXTENSION_WEEKS])
week_labels = [f"{w} wk" if w == 1 else f"{w} wks" for w in EXTENSION_WEEKS]

fig, (ax_val, ax_enbs) = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax_val.fill_between(
    weeks_arr,
    evsi_vals - 1.96 * evsi_se,
    evsi_vals + 1.96 * evsi_se,
    color="oxblood",
    alpha=0.18,
    lw=0,
    label="EVSI 95% MC interval",
)
ax_val.plot(
    weeks_arr, evsi_vals, color="oxblood", marker="o", lw=2.0, ms=5.5, label="EVSI"
)
ax_val.plot(
    weeks_arr,
    weeks_arr * WEEKLY_COST_K,
    color="ink",
    linestyle="--",
    marker="s",
    lw=1.5,
    ms=4.5,
    label="Delay cost (£4.5k/wk)",
)
ax_val.axhline(evppi_conversion.value, color="muted", linestyle=":", lw=1.3)
ax_val.text(
    1.0,
    evppi_conversion.value + 0.45,
    f"Conversion EVPPI (£{evppi_conversion.value:.2f}k)",
    color="muted",
    fontsize=8.5,
    ha="left",
    va="bottom",
)
ax_val.set(
    ylim=(0.0, 20.5),
    xlabel="Additional testing duration (10,000 visitors/week)",
    ylabel="Quarterly value or cost (£k)",
)
ax_val.set_xticks(weeks_arr, week_labels)
ax_val.legend(frameon=False, loc="lower right", fontsize=8.5)
plotting.serif_title("EVSI flattens while delay cost grows linearly", ax=ax_val)

bar_colors = ["oxblood" if w == best_weeks else "muted" for w in EXTENSION_WEEKS]
ax_enbs.bar(weeks_arr, enbs_vals, width=0.52, color=bar_colors, alpha=0.88, zorder=2)
ax_enbs.errorbar(
    weeks_arr,
    enbs_vals,
    yerr=1.96 * evsi_se,
    fmt="none",
    ecolor="ink",
    elinewidth=1.2,
    capsize=3.5,
    zorder=3,
)
ax_enbs.axhline(0.0, color="ink", lw=1.0, zorder=3)
for w, val, se in zip(EXTENSION_WEEKS, enbs_vals, evsi_se, strict=True):
    offset = 1.96 * se + 0.45
    ax_enbs.text(
        float(w),
        val + offset if val >= 0.0 else val - offset,
        _fmt_gbp_k(float(val)),
        color="oxblood" if w == best_weeks else "ink",
        fontsize=8.5,
        ha="center",
        va="bottom" if val >= 0.0 else "top",
    )
ax_enbs.set(
    ylim=(-5.8, 7.6),
    xlabel="Additional testing duration (10,000 visitors/week)",
    ylabel="Expected net benefit of sampling (£k)",
)
ax_enbs.set_xticks(weeks_arr, week_labels)
plotting.serif_title("One extra week maximises net benefit", ax=ax_enbs)
plt.show()

# %% [markdown]
# Extending the pilot by one additional week of 5,000 visitors per group yields
# an EVSI of £{glue:text}`ab_evsi_1w:.2f`k ± £{glue:text}`ab_evsi_1w_se:.2f`k
# against a £4.5k holding cost, delivering a peak ENBS of
# {glue:text}`ab_enbs_1w_str`. A second week raises EVSI to
# £{glue:text}`ab_evsi_2w:.2f`k ± £{glue:text}`ab_evsi_2w_se:.2f`k, yet the
# extra £4.5k delay cost pulls ENBS down to {glue:text}`ab_enbs_2w_str`. By
# week three EVSI reaches £{glue:text}`ab_evsi_3w:.2f`k ±
# £{glue:text}`ab_evsi_3w_se:.2f`k against £13.5k in cost, leaving ENBS
# essentially at break-even at {glue:text}`ab_enbs_3w_str` within Monte Carlo
# noise, before a four-week extension turns clearly negative at
# {glue:text}`ab_enbs_4w_str` on an EVSI of £{glue:text}`ab_evsi_4w:.2f`k ±
# £{glue:text}`ab_evsi_4w_se:.2f`k against £18.0k in cost.
#
# Both operational questions now have concrete quantitative answers. If
# leadership requires an immediate launch today under the 85% break-even
# standard, the team should ship `web_canary` rather than following the
# borderline $p$-value into `full_rollout`. Better still, if a short delay is
# permissible, the profit-maximising choice is to extend the pilot by exactly
# one week, collect 10,000 more visitors, and re-solve the rollout decision on
# the updated posterior.
#
# ## References
#
# ```{bibliography}
# :keyprefix: ab-
# :filter: docname in docnames
# ```
