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
# # Value of Information Analysis
#
# When posterior uncertainty leaves a decision close, collecting additional data
# can be more valuable than refining the model alone. Value of Information
# analysis, founded in Bayesian decision theory by
# {cite:t}`voi-raiffa1961applied`, places an explicit monetary ceiling on
# further research. In `wager`, the workflow progresses from the upper bound of
# resolving all uncertainty via EVPI, to isolating which uncertain parameter
# drives the decision via EVPPI, to valuing a finite-sample study against its
# cost via EVSI and ENBS.
#
# ## Setting up the decision problem
#
# Consider a regional utility deciding between two actions: `deploy` installs a
# grid-scale battery asset, whereas `status_quo` retains existing peaking
# contracts. Net present value in millions of pounds depends on three uncertain
# quantities represented by 4 MCMC chains of 750 draws each. Peak spread revenue
# is stored in `spread`, installation cost overrun in `overrun`, and a nuisance
# maintenance index in `maintenance` that affects both options equally and
# therefore plays no role in the choice.

# %%
import numpy as np
import xarray as xr
from myst_nb import glue

import wager

rng = np.random.default_rng(2026)
n_chains, n_draws = 4, 750

belief = wager.Belief.from_dataset(
    xr.Dataset(
        {
            "spread": (
                ("chain", "draw"),
                rng.normal(12.4, 3.2, size=(n_chains, n_draws)),
            ),
            "overrun": (
                ("chain", "draw"),
                rng.normal(11.8, 1.4, size=(n_chains, n_draws)),
            ),
            "maintenance": (
                ("chain", "draw"),
                rng.normal(0.0, 2.0, size=(n_chains, n_draws)),
            ),
        }
    )
)


def battery_payoff(action: str, draws: xr.Dataset) -> xr.DataArray:
    if action == "status_quo":
        return xr.zeros_like(draws["spread"])
    return draws["spread"] - draws["overrun"]


project = wager.Decision(
    belief,
    actions=["status_quo", "deploy"],
    payoff=battery_payoff,
)

baseline = project.solve()
baseline

# %% tags=["remove-input"]
base_best = str(baseline.best_action)
base_score = float(baseline.best_score)
base_se = float(baseline.table["mc_se"].sel(action=base_best))

glue("voi_base_best", base_best, display=False)
glue("voi_base_score", base_score, display=False)
glue("voi_base_se", base_se, display=False)

# %% [markdown]
# Under current uncertainty, `deploy` is preferred in expectation with a net
# present value of £{glue:text}`voi_base_score:.2f`m ± £{glue:text}`voi_base_se:.2f`m,
# yet posterior uncertainty in spreads and overruns leaves substantial downside
# risk.
#
# ## Perfect information: risk-neutral and risk-aware EVPI
#
# Calling `Decision.evpi` without arguments computes the classical Expected
# Value of Perfect Information under `ExpectedValue`. Because `wager` tracks
# per-draw paired differences across chains, the reported Monte Carlo standard
# error and split-chain effective sample size account for common random numbers
# and chain structure.

# %%
evpi_ev = project.evpi()
evpi_ev

# %% tags=["remove-input"]
evpi_ev_val = float(evpi_ev.value)
evpi_ev_se = float(evpi_ev.mc_se)
glue("voi_evpi_ev", evpi_ev_val, display=False)
glue("voi_evpi_ev_se", evpi_ev_se, display=False)

# %% [markdown]
# Eliminating all uncertainty before committing would be worth
# £{glue:text}`voi_evpi_ev:.2f`m ± £{glue:text}`voi_evpi_ev_se:.2f`m to a
# risk-neutral decision-maker. For any cash-invariant criterion such as `CVaR`,
# `MeanCVaR`, or `CARA`, passing the criterion directly to `Decision.evpi`
# evaluates the exact buying price of perfect information under that risk
# preference.

# %%
evpi_risk = project.evpi(wager.MeanCVaR(alpha=0.10, risk_weight=0.5))
evpi_risk

# %% tags=["remove-input"]
glue("voi_evpi_risk", float(evpi_risk.value), display=False)
glue("voi_evpi_risk_se", float(evpi_risk.mc_se), display=False)

# %% [markdown]
# Under `MeanCVaR(0.10, w=0.5)`, perfect foresight is worth
# £{glue:text}`voi_evpi_risk:.2f`m ± £{glue:text}`voi_evpi_risk_se:.2f`m,
# reflecting the combined value of lifting expected return and avoiding adverse
# tail realisations.
#
# ## Isolating key drivers with cross-fitted EVPPI
#
# Perfect information about every parameter is rarely attainable. Expected Value
# of Partial Perfect Information, or EVPPI, measures the gain from resolving a
# chosen subset of belief parameters while leaving all others uncertain.
# Following the nonparametric regression approach of
# {cite:t}`voi-strong2014estimating`, `Decision.evppi` estimates conditional
# expected payoffs via a penalised B-spline smoother and evaluates the induced
# decision rule out-of-fold across MCMC chains. Cross-fitting eliminates upward
# Jensen overfitting bias, leaving estimates unbiased even when a parameter
# carries zero information.

# %%
evppi_spread = project.evppi("spread")
evppi_spread

# %%
evppi_overrun = project.evppi("overrun")
evppi_overrun

# %%
evppi_noise = project.evppi("maintenance")
evppi_noise

# %% tags=["remove-input"]
glue("voi_evppi_spread", float(evppi_spread.value), display=False)
glue("voi_evppi_spread_se", float(evppi_spread.mc_se), display=False)
glue("voi_evppi_overrun", float(evppi_overrun.value), display=False)
glue("voi_evppi_overrun_se", float(evppi_overrun.mc_se), display=False)
glue("voi_evppi_noise", float(evppi_noise.value), display=False)
glue("voi_evppi_noise_se", float(evppi_noise.mc_se), display=False)

# %% [markdown]
# Resolving uncertainty in `spread` alone is worth
# £{glue:text}`voi_evppi_spread:.2f`m ± £{glue:text}`voi_evppi_spread_se:.2f`m,
# whereas resolving `overrun` is worth only
# £{glue:text}`voi_evppi_overrun:.2f`m ± £{glue:text}`voi_evppi_overrun_se:.2f`m.
# Meanwhile, `maintenance` produces an estimate of
# £{glue:text}`voi_evppi_noise:.2f`m ± £{glue:text}`voi_evppi_noise_se:.2f`m—centred
# on zero rather than artificially inflated—confirming that research effort
# should target market spreads rather than engineering overruns.
#
# ## Valuing a proposed study: EVSI and ENBS
#
# Real studies deliver noisy finite samples rather than perfect knowledge.
# Regression-based Expected Value of Sample Information, or EVSI, introduced by
# {cite:t}`voi-strong2015estimating`, applies the same cross-fitted smoother to
# simulated study summary statistics drawn conditional on each posterior sample.
#
# Suppose an analyst proposes commissioning a market metering study that
# observes $n$ independent regional pricing periods with observation standard
# deviation £4.5m around the true `spread`, and summarises the data by the
# sample mean. Passing a simulator callable and a `cost` in millions of pounds
# to `Decision.evsi` reports both EVSI and the Expected Net Benefit of Sampling,
# written ENBS and defined as $\text{EVSI} - \text{cost}$.


# %%
def make_metering_study(n_periods: int, obs_sd: float = 4.5):
    def simulate_summary(ds: xr.Dataset, gen: np.random.Generator) -> np.ndarray:
        return gen.normal(ds["spread"].values, obs_sd / np.sqrt(n_periods))

    return simulate_summary


pilot_small = project.evsi(
    simulate=make_metering_study(n_periods=16),
    seed=7,
    cost=0.25,
)
pilot_small

# %%
pilot_large = project.evsi(
    simulate=make_metering_study(n_periods=64),
    seed=7,
    cost=1.10,
)
pilot_large

# %% tags=["remove-input"]
glue("voi_evsi_small", float(pilot_small.value), display=False)
glue("voi_evsi_small_se", float(pilot_small.mc_se), display=False)
glue("voi_enbs_small", float(pilot_small.net_benefit or 0.0), display=False)
glue("voi_evsi_large", float(pilot_large.value), display=False)
glue("voi_evsi_large_se", float(pilot_large.mc_se), display=False)
glue("voi_enbs_large", float(pilot_large.net_benefit or 0.0), display=False)

# %% [markdown]
# A 16-period metering pilot costing £0.25m yields an EVSI of
# £{glue:text}`voi_evsi_small:.2f`m ± £{glue:text}`voi_evsi_small_se:.2f`m and a
# positive ENBS of £{glue:text}`voi_enbs_small:.2f`m, making the study worth
# funding before committing to deployment. Expanding the study to 64 periods at
# a cost of £1.10m raises EVSI to
# £{glue:text}`voi_evsi_large:.2f`m ± £{glue:text}`voi_evsi_large_se:.2f`m,
# which approaches the `spread` EVPPI ceiling of
# £{glue:text}`voi_evppi_spread:.2f`m, yet pushes ENBS to
# £{glue:text}`voi_enbs_large:.2f`m because the marginal information gain no
# longer justifies the extra £0.85m spend.
#
# ## References
#
# ```{bibliography}
# :keyprefix: voi-
# :filter: docname in docnames
# ```
