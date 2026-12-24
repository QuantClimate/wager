# wager

Framework-agnostic Bayesian decision analysis and Value of Information in Python.

`wager` sits downstream of `PyMC`, `NumPyro`, `Stan`, `GPJax`, `Impulso`, or raw `xarray` and NumPy draws, turning posterior uncertainty into risk-aware decisions alongside chain-aware Monte Carlo uncertainty estimates.

## Installation

```bash
pip install wager
```

`wager` requires Python 3.12 or later.

## Core Architecture

A decision analysis in `wager` flows through three immutable components. A `Belief` represents the decision-maker's current uncertainty over states of the world—typically posterior or posterior-predictive draws from a Bayesian model, though prior draws, ensemble forecasts, or Monte Carlo simulations work identically. Adopting the decision-theoretic term `Belief` rather than *trace* or *posterior* keeps the container agnostic to how draws were generated; typed constructors such as `from_datatree`, `from_inferencedata`, `from_dataset`, `from_dataframe`, and `from_mapping` ingest them into an `xarray`-backed dataset while preserving `("chain", "draw")` sampling structure and domain coordinates. A `Criterion` (or `DifferentiableCriterion`, or user-supplied scoring rule via `from_callable`) maps outcome draws to scalar scores under risk preferences including `ExpectedValue`, `CVaR`, `MeanCVaR`, `CARA`, and `ThresholdProbability`. Finally, `Decision` combines a belief, a discrete action set, and either a payoff or positive-loss function to support `solve()`, `compare()`, and `evpi()`.

## Learn more

- [Risk-Aware Decisions with wager](tutorials/quickstart.py) — end-to-end payoff, positive-loss, EVPI, and custom criteria walkthrough
- [Value of Information Analysis](tutorials/voi.py) — risk-aware EVPI, cross-fitted EVPPI, and EVSI / ENBS study valuation
- [Parametric Frost Protection and Weather Insurance](tutorials/weather_insurance.py) — PyMC frost-risk modelling, tail-risk protection under basis risk, and pre-season forecast valuation
- [API Reference](reference/index.md) — complete public API documentation

```{toctree}
:hidden:
:maxdepth: 1
:caption: Tutorials

tutorials/quickstart
tutorials/voi
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Case Studies

tutorials/weather_insurance
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

reference/index
```
