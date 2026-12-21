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
# `wager` turns posterior or posterior-predictive draws (`xarray.DataTree`,
# `arviz.InferenceData`, `xarray.Dataset`, dicts, or DataFrames) into
# risk-aware decisions with honest MCMC Monte Carlo uncertainty.

# %%
import numpy as np
import xarray as xr

import wager

# %% [markdown]
# ## 1. Payoff framing: multi-store inventory from an ArviZ-style `DataTree`
#
# Suppose a Bayesian demand model produced 4 MCMC chains of 500 draws each for
# two stores (`north` and `south`). `wager` preserves the `("chain", "draw")`
# structure and domain coordinates (`store`) inside your payoff function.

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
# ### Compare risk-neutral and risk-averse criteria
#
# Every result exposes an `xarray.Dataset` at `.table` containing scores,
# chain-aware `mc_se`, paired Common-Random-Numbers `diff` / `diff_se` against
# the winning action, expected regret, `prob_best`, and split-chain `ess`.

# %%
ev = inventory.solve(wager.ExpectedValue())
print(ev)

# %%
comparison = inventory.compare(
    [
        wager.ExpectedValue(),
        wager.MeanCVaR(alpha=0.05, risk_weight=0.5),
        wager.CVaR(alpha=0.05),
        wager.CARA.from_risk_tolerance(tolerance=500.0),
    ]
)
print(comparison)

# %% [markdown]
# ### Value of Perfect Information (EVPI)
#
# Before paying for better demand data, check the maximum amount perfect
# knowledge of demand could ever be worth:

# %%
print(inventory.evpi())

# %% [markdown]
# ## 2. Native positive-loss framing: multi-horizon fuel hedging
#
# When working in costs or damages, pass `loss=` (or `Decision.from_losses`).
# Scores, `CVaR`, and `expected` stay in **positive loss units** (lower is
# better), while `CVaR(0.05)` measures the worst 5% highest-cost tail.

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
        return float((92.0 * discount).sum())  # locked-in forward contract
    blended = (1.0 - hedge_ratio) * draws["fuel"] + hedge_ratio * 92.0
    return (blended * discount).sum(dim="horizon")


fuel_belief = wager.Belief.from_datatree(forecast_dt, group="posterior_predictive")
hedging = wager.Decision(
    fuel_belief,
    actions=[0.0, 0.25, 0.5, 0.75, 1.0],
    loss=hedging_cost,
)

print(hedging.solve(wager.CVaR(alpha=0.05)))
print(hedging.evpi())

# %% [markdown]
# ## 3. Custom criteria with `from_callable`
#
# Any function reducing the `"sample"` dimension of an `xarray.DataArray` can
# be wrapped as a `Criterion` and automatically gets paired block-bootstrap
# uncertainty estimates:

# %%
median_criterion = wager.from_callable(
    lambda p: p.median(dim="sample"),
    name="median",
)
print(hedging.solve(median_criterion))
