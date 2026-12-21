# wager

**Framework-agnostic Bayesian decision analysis and Value of Information in Python.**

`wager` sits downstream of `PyMC`, `NumPyro`, `Stan`, `GPJax`, `Impulso`, or raw `xarray`/NumPy draws and turns posterior uncertainty into risk-aware decisions with honest MCMC Monte Carlo uncertainty.

## Installation

```bash
pip install wager
```

## Core Architecture

- **`Belief`**: library-agnostic `xarray`-backed posterior container with typed constructors (`from_datatree`, `from_dataset`, `from_dataframe`, `from_mapping`, ...) preserving `("chain", "draw")` and domain coordinates.
- **`Criterion`, `DifferentiableCriterion`, & `from_callable`**: risk-aware scoring seam (`ExpectedValue`, `CVaR`, `MeanCVaR`, `CARA`).
- **`Decision`**: immutable discrete decision problem with native payoff/loss framing, `solve()`, `compare()`, and `evpi()`.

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
