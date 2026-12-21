# wager

Framework-agnostic Bayesian decision analysis and Value of Information in Python.

`wager` sits downstream of your probabilistic programming or forecasting stack (`PyMC`, `NumPyro`, `Stan`, `GPJax`, `Impulso`, or raw `xarray`/NumPy/DataFrame draws) and turns posterior uncertainty into risk-aware decisions with honest MCMC Monte Carlo uncertainty.

> **Status:** Early pre-alpha (`0.0.x`). Core `xarray`-backed `Belief`, `Criterion` seam (`ExpectedValue`, `CVaR`, `MeanCVaR`, `CARA`, `from_callable`), native payoff/loss `Decision`, `compare()`, chain-aware ESS/MCSE, and `evpi()` are in place.

## Installation

```bash
pip install wager
```

Requires Python 3.12 or later.

## Quickstart

```python
import numpy as np
import xarray as xr
import wager

rng = np.random.default_rng(42)
demand = xr.DataArray(
    rng.lognormal(mean=np.log(100.0), sigma=0.35, size=(4, 500)),
    dims=("chain", "draw"),
)
idata = xr.DataTree.from_dict({"posterior_predictive": xr.Dataset({"demand": demand})})


def net_profit(order_qty, draws):
    sold = np.minimum(order_qty, draws["demand"])
    return 14.0 * sold - 6.0 * order_qty


belief = wager.Belief.from_datatree(idata, group="posterior_predictive")
problem = wager.Decision(
    belief,
    actions=[80, 100, 120, 140],
    payoff=net_profit,
)

print(problem.compare())  # ExpectedValue, MeanCVaR(0.05), CVaR(0.05)
print(problem.evpi())  # Expected Value of Perfect Information + chain-aware MCSE
```

See [docs/tutorials/quickstart.py](docs/tutorials/quickstart.py) for a complete walkthrough including native positive-loss framing and custom criteria via `wager.from_callable`.

## License

MIT
