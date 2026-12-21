# ADR-0001: xarray-backed Belief without importing `arviz`

- **Status:** Accepted

## Context

Practitioners arrive from PyMC, NumPyro, Stan, GPJax, Impulso, DataFrames, or raw arrays, and across both ArviZ 0.x (`InferenceData`) and ArviZ 1.x (`xarray.DataTree`). Importing `arviz` directly couples `wager` to a heavy optional dependency and triggers ArviZ 0.x/1.x migration warnings.

## Decision

Back `Belief` directly with `xarray.Dataset`. Handle `xarray.DataTree` natively for ArviZ 1.x, duck-type ArviZ 0.x via `.groups()`, use `narwhals` for DataFrames, and use `arviz-stats` (which does not pull in `arviz` or plotting/PPL packages) for MCMC ESS/MCSE.

## Consequences

- `wager` stays free of `arviz`, `pymc`, `jax`, `matplotlib`, and `polars` (enforced by Ruff `TID251` and the `wheel-install` CI job).
- `arviz-stats>=1.4` sets the floor at Python `>=3.12`, NumPy `>=2.0`, SciPy `>=1.16`.
