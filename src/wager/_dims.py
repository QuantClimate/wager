"""Internal helpers for canonical xarray sampling dimensions and validation."""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np
import xarray as xr

from wager.config import Constants as C
from wager.types import XArrayT


def detect_sample_dims(dims: Sequence[Hashable]) -> tuple[str, ...]:
    """Identify canonical sampling dims: ``('chain', 'draw')`` or ``('sample',)``."""
    dim_set = set(dims)
    if C.CHAIN_DIM in dim_set and C.DRAW_DIM in dim_set:
        return C.MCMC_DIMS
    if C.SAMPLE_DIM in dim_set:
        return (C.SAMPLE_DIM,)
    if C.DRAW_DIM in dim_set:
        return (C.DRAW_DIM,)
    raise ValueError(
        f"Could not infer sample dimensions. Expected {C.MCMC_DIMS!r}, "
        f"{C.SAMPLE_DIM!r}, or {C.DRAW_DIM!r}; found dims {tuple(dims)!r}."
    )


def normalize_dataset(
    ds: xr.Dataset,
    *,
    vars: Sequence[str] | None = None,
) -> tuple[xr.Dataset, tuple[str, ...]]:
    """Normalize a dataset onto leading canonical sample dims."""
    if vars is not None:
        missing = [v for v in vars if v not in ds.data_vars]
        if missing:
            raise KeyError(
                f"Variables {missing!r} not found. Available: {list(ds.data_vars)}."
            )
        ds = ds[list(vars)]

    if not ds.data_vars:
        raise ValueError("Belief requires at least one variable.")

    raw_sample_dims = detect_sample_dims(tuple(ds.dims))
    if raw_sample_dims == (C.DRAW_DIM,):
        ds = ds.rename_dims({C.DRAW_DIM: C.SAMPLE_DIM})
        if C.DRAW_DIM in ds.coords:
            ds = ds.rename_vars({C.DRAW_DIM: C.SAMPLE_DIM})
        sample_dims: tuple[str, ...] = (C.SAMPLE_DIM,)
    else:
        sample_dims = raw_sample_dims

    for name, da in ds.data_vars.items():
        if not set(sample_dims).issubset(da.dims):
            raise ValueError(
                f"Variable {name!r} has dims {da.dims!r}, missing {sample_dims!r}."
            )
        if not np.issubdtype(da.dtype, np.number):
            raise ValueError(
                f"Variable {name!r} must be numeric (got dtype {da.dtype}). "
                "Select numeric variables with `vars=[...]`."
            )

    n_samples = int(np.prod([ds.sizes[d] for d in sample_dims]))
    if n_samples == 0:
        raise ValueError("Belief must contain at least one draw.")

    normalized = ds.transpose(*sample_dims, ...)
    return normalized, sample_dims


def stack_samples(obj: XArrayT, sample_dims: tuple[str, ...]) -> XArrayT:
    """Return a view with a single leading ``'sample'`` dimension."""
    if sample_dims == (C.SAMPLE_DIM,):
        return obj.transpose(C.SAMPLE_DIM, ...)
    stacked = obj.stack({C.SAMPLE_DIM: sample_dims})
    return stacked.transpose(C.SAMPLE_DIM, ...)


def require_finite(values: np.ndarray, label: str) -> None:
    """Raise ValueError if ``values`` contains NaN or Inf."""
    n_bad = int(np.size(values) - np.sum(np.isfinite(values)))
    if n_bad > 0:
        raise ValueError(f"{label} contains {n_bad} non-finite (NaN/Inf) value(s).")
