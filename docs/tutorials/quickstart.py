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
# # Risk-Aware Decisions with wager
#
# Bayesian inference produces posterior or posterior-predictive draws, yet most
# operational questions require committing to a single action under uncertainty.
# The `wager` library sits downstream of inference outputs—whether stored as an
# `xarray.DataTree`, an `arviz.InferenceData`, an `xarray.Dataset`, a mapping,
# or a DataFrame—and maps posterior draws to risk-aware decisions alongside
# chain-aware Monte Carlo uncertainty estimates.
#
# This walkthrough covers three core workflows: maximising net profit in a
# multi-store inventory problem, minimising positive losses in a multi-horizon
# fuel hedging problem, and evaluating a custom criterion via `from_callable`.

# %%
import numpy as np
import xarray as xr

import wager

# %% [markdown]
# ## Payoff framing: multi-store inventory
#
# Suppose a Bayesian demand model yields 4 Markov chain Monte Carlo (MCMC)
# chains of 500 draws each—2,000 posterior-predictive draws in total—for two
# retail stores (`north` and `south`). Each store faces log-normal demand with
# median 100 units and log-scale standard deviation 0.35. Units sell for 14.0 and
# cost 6.0 to procure, so ordering too little forfeits margin of 8.0 per unit
# whereas over-ordering incurs a sunk cost of 6.0 per unsold unit.
#
# In Bayesian decision theory, the distribution over unknown states is referred
# to as the decision-maker's *belief*—here, simply the posterior-predictive
# draws from the demand model. Passing the `DataTree` to
# `wager.Belief.from_datatree` wraps those draws while preserving the
# `("chain", "draw")` sampling structure together with the domain coordinate
# `store`. The payoff function then operates directly on the named `xarray`
# dimensions and sums net profit across both stores for each candidate order
# quantity in `[70, 90, 110, 130, 150]`.

# %%
rng = np.random.default_rng(42)
demand = xr.DataArray(
    rng.lognormal(mean=np.log(100.0), sigma=0.35, size=(4, 500, 2)),
    dims=("chain", "draw", "store"),
    coords={"store": ["north", "south"]},
)
idata = xr.DataTree.from_dict({"posterior_predictive": xr.Dataset({"demand": demand})})


def net_profit(order_qty: int, draws: xr.Dataset) -> xr.DataArray:
    sold = np.minimum(order_qty, draws["demand"])
    return (14.0 * sold - 6.0 * order_qty).sum(dim="store")


demand_belief = wager.Belief.from_datatree(idata, group="posterior_predictive")
inventory = wager.Decision(
    demand_belief,
    actions=[70, 90, 110, 130, 150],
    payoff=net_profit,
)

# %% [markdown]
# ### Solving and comparing criteria
#
# Calling `Decision.solve` with `ExpectedValue()` evaluates the risk-neutral
# expected payoff for every action and returns a `DecisionResult` whose `.table`
# attribute holds an `xarray.Dataset` of diagnostics. Alongside each action's
# score, `wager` reports its split-chain effective sample size (`ess`) and
# Monte Carlo standard error (`mc_se`) following {cite:t}`vehtari2021rank`,
# paired Common-Random-Numbers differences (`diff` and `diff_se`) against the
# winning action, expected regret, and the posterior probability of being best
# (`prob_best`).

# %%
ev_result = inventory.solve(wager.ExpectedValue())
ev_result

# %% tags=["remove-input"]
from myst_nb import glue

ev_best = int(ev_result.best_action)
ev_best_score = float(ev_result.table["score"].sel(action=ev_best))
ev_best_se = float(ev_result.table["mc_se"].sel(action=ev_best))
ev_gap_90 = float(-ev_result.table["diff"].sel(action=90))
ev_gap_90_se = float(ev_result.table["diff_se"].sel(action=90))
ev_gap_z = ev_gap_90 / ev_gap_90_se

glue("ev_best", ev_best, display=False)
glue("ev_best_score", ev_best_score, display=False)
glue("ev_best_se", ev_best_se, display=False)
glue("ev_gap_90", ev_gap_90, display=False)
glue("ev_gap_90_se", ev_gap_90_se, display=False)
glue("ev_gap_z", ev_gap_z, display=False)

# %% [markdown]
# Under expected net profit, ordering {glue:text}`ev_best` units per store
# maximises expected return at {glue:text}`ev_best_score:.1f` ±
# {glue:text}`ev_best_se:.2f`. Because the same posterior draws evaluate every
# action, the paired difference against ordering 90 units is estimated tightly
# at {glue:text}`ev_gap_90:.2f` ± {glue:text}`ev_gap_90_se:.2f`, placing the
# winning action {glue:text}`ev_gap_z:.1f` Monte Carlo standard errors ahead of
# the runner-up.
#
# Risk preferences often shift the preferred action away from the risk-neutral
# optimum. Comparing `ExpectedValue()` against Conditional Value-at-Risk
# (`CVaR`, following {cite:t}`rockafellar2000cvar`), a convex `MeanCVaR` blend
# with equal weight on the mean and the worst 5% tail, and the Constant
# Absolute Risk Aversion (`CARA`) exponential certainty equivalent of
# {cite:t}`pratt1964risk` with risk tolerance 500.0 shows how downside
# sensitivity changes the decision.

# %%
comparison = inventory.compare(
    [
        wager.ExpectedValue(),
        wager.MeanCVaR(alpha=0.05, risk_weight=0.5),
        wager.CVaR(alpha=0.05),
        wager.CARA.from_risk_tolerance(tolerance=500.0),
    ]
)
comparison

# %% tags=["remove-input"]
mcvar_best = int(comparison.winners["mean_cvar(0.05, w=0.5)"])
cvar_best = int(comparison.winners["cvar(0.05)"])
cara_best = int(comparison.winners["cara(0.002)"])
cvar_70_score = float(comparison.table["score"].sel(criterion="cvar(0.05)", action=70))
cvar_110_score = float(
    comparison.table["score"].sel(criterion="cvar(0.05)", action=110)
)
cvar_gain = cvar_70_score - cvar_110_score

glue("mcvar_best", mcvar_best, display=False)
glue("cvar_best", cvar_best, display=False)
glue("cara_best", cara_best, display=False)
glue("cvar_70_score", cvar_70_score, display=False)
glue("cvar_110_score", cvar_110_score, display=False)
glue("cvar_gain", cvar_gain, display=False)

# %% [markdown]
# The four criteria diverge systematically as aversion to downside outcomes
# increases. `MeanCVaR(0.05, w=0.5)` lowers the optimal order from
# {glue:text}`ev_best` to {glue:text}`mcvar_best` units and `CARA(0.002)`
# likewise selects {glue:text}`cara_best` units, while pure `CVaR(0.05)` lowers
# it further to {glue:text}`cvar_best` units. That conservative order raises the
# mean profit in the worst 5% of demand scenarios from
# {glue:text}`cvar_110_score:.1f` to {glue:text}`cvar_70_score:.1f`, an
# improvement of {glue:text}`cvar_gain:.1f` in tail payoff.
#
# ### Value of Perfect Information
#
# Before commissioning a better demand forecast, a decision-maker can compute
# the Expected Value of Perfect Information (EVPI), introduced in Bayesian
# decision analysis by {cite:t}`raiffa1961applied`. Calling `Decision.evpi`
# measures the expected gain from knowing demand before choosing an order
# quantity, placing a strict upper bound on what any data-collection effort
# could be worth.

# %%
inventory_evpi = inventory.evpi()
inventory_evpi

# %% tags=["remove-input"]
inv_evpi_val = float(inventory_evpi.value)
inv_evpi_se = float(inventory_evpi.mc_se)
inv_evpi_pct = 100.0 * inv_evpi_val / float(inventory_evpi.current_score)

glue("inv_evpi_val", inv_evpi_val, display=False)
glue("inv_evpi_se", inv_evpi_se, display=False)
glue("inv_evpi_pct", inv_evpi_pct, display=False)
glue("inv_perfect_payoff", float(inventory_evpi.perfect_info_score), display=False)

# %% [markdown]
# Eliminating demand uncertainty altogether would raise expected net profit from
# {glue:text}`ev_best_score:.1f` to {glue:text}`inv_perfect_payoff:.1f`, giving
# an EVPI of {glue:text}`inv_evpi_val:.1f` ± {glue:text}`inv_evpi_se:.2f`
# ({glue:text}`inv_evpi_pct:.1f`% of the current expected profit). Any
# forecasting programme costing more than {glue:text}`inv_evpi_val:.1f` per
# cycle cannot justify itself in expected profit terms alone.
#
# ## Native positive-loss framing: multi-horizon fuel hedging
#
# Many operational problems are naturally expressed in positive costs or damages
# where lower values are better. Passing `loss=` (or calling
# `Decision.from_losses`) keeps reported scores, `CVaR`, and `expected` values
# in positive loss units rather than negated payoffs, so `CVaR(0.05)` directly
# reports the average cost across the 5% highest-cost scenarios.
#
# Consider hedging fuel exposure across 4 future horizons with per-period
# discount factor 0.98. Spot prices follow a log-normal predictive distribution
# centred at 85.0 with log-scale standard deviation 0.25, while a forward
# contract locks in a price of 92.0. The candidate actions are hedge ratios from
# 0.0 (unhedged) to 1.0 (fully hedged) in increments of 0.25.

# %%
fuel_prices = xr.DataArray(
    rng.lognormal(mean=np.log(85.0), sigma=0.25, size=(4, 500, 4)),
    dims=("chain", "draw", "horizon"),
    coords={"horizon": [1, 2, 3, 4]},
)
forecast_dt = xr.DataTree.from_dict(
    {"posterior_predictive": xr.Dataset({"fuel": fuel_prices})}
)
discount = xr.DataArray(
    0.98 ** np.arange(4), dims=("horizon",), coords={"horizon": [1, 2, 3, 4]}
)


def hedging_cost(hedge_ratio: float, draws: xr.Dataset) -> xr.DataArray | float:
    if hedge_ratio == 1.0:
        return float((92.0 * discount).sum())
    blended = (1.0 - hedge_ratio) * draws["fuel"] + hedge_ratio * 92.0
    return (blended * discount).sum(dim="horizon")


fuel_belief = wager.Belief.from_datatree(forecast_dt, group="posterior_predictive")
hedging = wager.Decision(
    fuel_belief,
    actions=[0.0, 0.25, 0.5, 0.75, 1.0],
    loss=hedging_cost,
)

hedging_cvar = hedging.solve(wager.CVaR(alpha=0.05))
hedging_cvar

# %% tags=["remove-input"]
hedge_cvar_best = float(hedging_cvar.best_action)
hedge_cvar_full = float(hedging_cvar.table["score"].sel(action=1.0))
hedge_cvar_none = float(hedging_cvar.table["score"].sel(action=0.0))
hedge_cvar_none_se = float(hedging_cvar.table["mc_se"].sel(action=0.0))
hedge_cvar_drop = hedge_cvar_none - hedge_cvar_full
hedge_cvar_drop_pct = 100.0 * hedge_cvar_drop / hedge_cvar_none
hedge_ev_none = float(hedging_cvar.table["expected"].sel(action=0.0))
hedge_ev_premium = hedge_cvar_full - hedge_ev_none
hedge_ev_premium_pct = 100.0 * hedge_ev_premium / hedge_ev_none

glue("hedge_cvar_best", hedge_cvar_best, display=False)
glue("hedge_cvar_full", hedge_cvar_full, display=False)
glue("hedge_cvar_none", hedge_cvar_none, display=False)
glue("hedge_cvar_none_se", hedge_cvar_none_se, display=False)
glue("hedge_cvar_drop", hedge_cvar_drop, display=False)
glue("hedge_cvar_drop_pct", hedge_cvar_drop_pct, display=False)
glue("hedge_ev_none", hedge_ev_none, display=False)
glue("hedge_ev_premium", hedge_ev_premium, display=False)
glue("hedge_ev_premium_pct", hedge_ev_premium_pct, display=False)

# %% [markdown]
# Minimising `CVaR(0.05)` selects the fully hedged contract at a hedge ratio of
# {glue:text}`hedge_cvar_best:.1f`, locking in a deterministic discounted cost
# of {glue:text}`hedge_cvar_full:.1f` with zero Monte Carlo error. Relative to
# remaining unhedged, where the worst 5% tail averages
# {glue:text}`hedge_cvar_none:.1f` ± {glue:text}`hedge_cvar_none_se:.2f`, full
# hedging cuts tail loss by {glue:text}`hedge_cvar_drop:.1f`
# ({glue:text}`hedge_cvar_drop_pct:.1f`%) in exchange for an expected-cost
# premium of {glue:text}`hedge_ev_premium:.1f`
# ({glue:text}`hedge_ev_premium_pct:.1f`% above the unhedged expected cost of
# {glue:text}`hedge_ev_none:.1f`).
#
# Evaluating EVPI on the same loss-framed decision quantifies how much advance
# knowledge of spot prices would reduce expected discounted cost.

# %%
hedging_evpi = hedging.evpi()
hedging_evpi

# %% tags=["remove-input"]
hedge_evpi_val = float(hedging_evpi.value)
hedge_evpi_se = float(hedging_evpi.mc_se)
hedge_perfect_loss = float(hedging_evpi.perfect_info_score)
hedge_evpi_pct = 100.0 * hedge_evpi_val / float(hedging_evpi.current_score)

glue("hedge_evpi_val", hedge_evpi_val, display=False)
glue("hedge_evpi_se", hedge_evpi_se, display=False)
glue("hedge_perfect_loss", hedge_perfect_loss, display=False)
glue("hedge_evpi_pct", hedge_evpi_pct, display=False)

# %% [markdown]
# Perfect foresight of fuel prices would lower expected discounted cost from
# {glue:text}`hedge_ev_none:.1f` to {glue:text}`hedge_perfect_loss:.1f`, an EVPI
# of {glue:text}`hedge_evpi_val:.2f` ± {glue:text}`hedge_evpi_se:.2f`
# ({glue:text}`hedge_evpi_pct:.1f`% of baseline expected cost).
#
# ## Custom criteria with `from_callable`
#
# Built-in criteria (`ExpectedValue`, `CVaR`, `MeanCVaR`, and `CARA`) implement
# analytical influence functions so their Monte Carlo standard errors and
# split-chain effective sample sizes are computed directly. Any user-supplied
# function that reduces the `"sample"` dimension of an `xarray.DataArray` can
# be wrapped via `wager.from_callable`. When no analytical influence function is
# provided, `wager` automatically estimates `mc_se` and paired `diff_se` using
# the per-chain circular block bootstrap of {cite:t}`politis1992circular` to
# respect MCMC autocorrelation.

# %%
median_criterion = wager.from_callable(
    lambda p: p.median(dim="sample"),
    name="median",
)
hedging_median = hedging.solve(median_criterion)
hedging_median

# %% tags=["remove-input"]
med_best = float(hedging_median.best_action)
med_best_score = float(hedging_median.table["score"].sel(action=med_best))
med_best_se = float(hedging_median.table["mc_se"].sel(action=med_best))
med_diff_1 = float(hedging_median.table["diff"].sel(action=1.0))
med_diff_1_se = float(hedging_median.table["diff_se"].sel(action=1.0))

glue("med_best", med_best, display=False)
glue("med_best_score", med_best_score, display=False)
glue("med_best_se", med_best_se, display=False)
glue("med_diff_1", med_diff_1, display=False)
glue("med_diff_1_se", med_diff_1_se, display=False)

# %% [markdown]
# Because the log-normal fuel cost distribution is right-skewed, minimising
# median cost favours remaining unhedged at a hedge ratio of
# {glue:text}`med_best:.1f` and a median discounted cost of
# {glue:text}`med_best_score:.1f` ± {glue:text}`med_best_se:.2f`, saving
# {glue:text}`med_diff_1:.1f` ± {glue:text}`med_diff_1_se:.2f` relative to the
# locked-in forward contract.
#
# ## References
#
# ```{bibliography}
# :filter: docname in docnames
# ```
