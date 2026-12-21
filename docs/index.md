# wager

Framework-agnostic Bayesian decision analysis and Value of Information in Python.

`wager` sits downstream of `PyMC`, `NumPyro`, `Stan`, `GPJax`, `Impulso`, or raw `xarray` and NumPy draws, turning posterior uncertainty into risk-aware decisions alongside chain-aware Monte Carlo uncertainty estimates.

## Installation

```bash
pip install wager
```

`wager` requires Python 3.12 or later.

## Core Architecture

A decision analysis in `wager` flows through three immutable components. A `Belief` wraps posterior or posterior-predictive draws in an `xarray`-backed container through typed constructors such as `from_datatree`, `from_dataset`, `from_dataframe`, and `from_mapping`, preserving `("chain", "draw")` sampling structure and any domain coordinates. A `Criterion` (or `DifferentiableCriterion`, or user-supplied scoring rule via `from_callable`) maps outcome draws to scalar scores under risk preferences including `ExpectedValue`, `CVaR`, `MeanCVaR`, and `CARA`. Finally, `Decision` combines a belief, a discrete action set, and either a payoff or positive-loss function to support `solve()`, `compare()`, and `evpi()`.

## Learn more

- [Risk-Aware Decisions with wager](tutorials/quickstart.py) — end-to-end payoff, positive-loss, EVPI, and custom criteria walkthrough
- [API Reference](reference/index.md) — complete public API documentation

```{toctree}
:hidden:
:maxdepth: 1
:caption: Tutorials

tutorials/quickstart
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

reference/index
```
