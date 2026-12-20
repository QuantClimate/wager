# wager

**Framework-agnostic Bayesian decision analysis and Value of Information in Python.**

`wager` sits downstream of `PyMC`, `NumPyro`, `Stan`, `GPJax`, `Impulso`, or raw `xarray`/NumPy draws and turns posterior uncertainty into risk-aware decisions with honest MCMC Monte Carlo uncertainty.

## Installation

```bash
pip install wager
```

## Core Architecture

- **`Belief` & `as_belief`**: library-agnostic `xarray`-backed posterior container preserving `("chain", "draw")` and domain coordinates.
- **`Criterion` & `from_callable`**: risk-aware scoring seam (`ExpectedValue`, `CVaR`, `MeanCVaR`, `CARA`).
- **`Decision`**: immutable discrete decision problem with native payoff/loss framing, `solve()`, `compare()`, and `evpi()`.

```{toctree}
:maxdepth: 1
:caption: Tutorials

tutorials/quickstart
```

```{toctree}
:maxdepth: 1
:caption: Reference

reference/index
```
