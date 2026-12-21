# wager

[![PyPI version](https://img.shields.io/pypi/v/wager)](https://pypi.org/project/wager/)
[![Python versions](https://img.shields.io/pypi/pyversions/wager)](https://pypi.org/project/wager/)
[![CI](https://img.shields.io/github/actions/workflow/status/QuantClimate/wager/ci.yml?branch=main&label=CI)](https://github.com/QuantClimate/wager/actions/workflows/ci.yml?query=branch%3Amain)
[![Documentation](https://img.shields.io/github/actions/workflow/status/QuantClimate/wager/build_docs.yml?branch=main&label=docs)](https://wager.quantclimate.com/)
[![License](https://img.shields.io/github/license/QuantClimate/wager)](https://github.com/QuantClimate/wager/blob/main/LICENSE)

Framework-agnostic Bayesian decision analysis and Value of Information in Python.

`wager` sits downstream of your probabilistic programming or forecasting stack (`PyMC`, `NumPyro`, `Stan`, `GPJax`, `Impulso`, or raw `xarray`, NumPy, and DataFrame draws) and turns posterior uncertainty into risk-aware decisions with honest MCMC Monte Carlo uncertainty.

The library is in early pre-alpha (`0.0.x`). The core `xarray`-backed `Belief` container, the `Criterion` seam (`ExpectedValue`, `CVaR`, `MeanCVaR`, `CARA`, and `from_callable`), native payoff and positive-loss `Decision` problems, `compare()`, chain-aware effective sample size and Monte Carlo standard errors, and `evpi()` are in place.

## Documentation

Full guides and API documentation are hosted at [wager.quantclimate.com](https://wager.quantclimate.com/). Start with the [quickstart tutorial](https://wager.quantclimate.com/tutorials/quickstart.html) for an end-to-end walkthrough of payoff framing, positive-loss framing, EVPI, and custom criteria, or browse the [API reference](https://wager.quantclimate.com/reference/) for class and method signatures.

## Installation

```bash
pip install wager
```

`wager` requires Python 3.12 or later.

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

See the [quickstart tutorial](https://wager.quantclimate.com/tutorials/quickstart.html) for a complete walkthrough including native positive-loss framing and custom criteria via `wager.from_callable`.

## Contributing

Contributions, bug reports, and feature requests are welcome via [GitHub Issues](https://github.com/QuantClimate/wager/issues). See the [contributing guide](https://github.com/QuantClimate/wager/blob/main/CONTRIBUTING.md) for local environment setup, testing, and documentation checks.

## Citation

If you use `wager` in your research, please cite it using the metadata in [CITATION.cff](https://github.com/QuantClimate/wager/blob/main/CITATION.cff) or GitHub's "Cite this repository" panel.

```bibtex
@software{pinder_wager,
  author  = {Pinder, Thomas},
  title   = {wager: Framework-agnostic Bayesian decision analysis and Value of Information in Python},
  url     = {https://wager.quantclimate.com/},
  license = {MIT},
  year    = {2026}
}
```

## License

`wager` is released under the [MIT License](https://github.com/QuantClimate/wager/blob/main/LICENSE).
