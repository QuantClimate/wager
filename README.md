# wager

Framework-agnostic Bayesian decision analysis and Value of Information in Python.

`wager` sits downstream of your probabilistic programming or forecasting stack (`PyMC`, `NumPyro`, `Stan`, `GPJax`, `Impulso`, or raw NumPy/DataFrame posterior draws) and turns posterior uncertainty into defensible decisions.

> **Status:** Early pre-alpha (`0.0.1`). The core `Belief` and `Criterion` protocols, discrete decision evaluation (`ExpectedValue`, `CVaR`), and `EVPI` are live; continuous actions, EVPPI/EVSI, stochastic dominance, and decision sensitivity analysis are next.

## Installation

```bash
pip install wager
```

Requires Python 3.11 or later.

## Quickstart

```python
import numpy as np
import wager

rng = np.random.default_rng(42)
belief = {
    "demand": rng.normal(loc=100.0, scale=20.0, size=10_000),
}


def net_profit(order_qty, draws):
    sold = np.minimum(order_qty, np.maximum(draws["demand"], 0.0))
    return 12.0 * sold - 5.0 * order_qty


problem = wager.Decision(
    belief=belief,
    actions=[80, 100, 120, 140],
    payoff=net_profit,
)

# Risk-neutral optimal decision
ev = problem.solve(wager.ExpectedValue())
print(ev.best_action, ev.best_score)

# Tail-risk-averse decision (mean of worst 5% of outcomes)
tail = problem.solve(wager.CVaR(alpha=0.05))
print(tail.best_action, tail.best_score)

# Maximum amount worth paying for perfect demand information
evpi = problem.evpi()
print(f"EVPI = {evpi.value:.2f} +/- {evpi.mc_se:.2f}")
```

## Core Protocols

`wager` is built around two runtime-checkable protocols so you can plug in custom posterior containers or custom risk preferences without inheritance boilerplate:

- `wager.Belief`: any object exposing `n_draws`, `variables`, and `as_dict()`. `wager.as_belief(...)` automatically adapts dicts of arrays, Polars/Pandas DataFrames, and duck-typed ArviZ `InferenceData` / `xarray` objects.
- `wager.Criterion`: any object exposing `name` and `score(payoffs) -> scores`, where `payoffs` has shape `(n_draws, n_actions)`.

## License

MIT
