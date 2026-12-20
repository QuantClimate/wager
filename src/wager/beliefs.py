"""xarray-backed Belief container and library-agnostic ingestion adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import singledispatch
from typing import Any

import narwhals as nw
import numpy as np
import xarray as xr

from wager._dims import normalise_dataset, stack_samples
from wager.config import Constants as C


@dataclass(frozen=True)
class Belief:
    """Posterior belief over uncertain states backed by an ``xarray.Dataset``.

    Preserves ``('chain', 'draw')`` dims on MCMC inputs and uses ``('sample',)``
    on flat arrays or tables, keeping all trailing domain coordinates intact.
    """

    dataset: xr.Dataset
    sample_dims: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, xr.Dataset):
            raise TypeError(
                "dataset must be an xarray.Dataset, "
                f"got {type(self.dataset).__name__!r}."
            )
        if self.sample_dims not in (C.MCMC_DIMS, (C.SAMPLE_DIM,)):
            raise ValueError(
                f"sample_dims must be {C.MCMC_DIMS!r} or {(C.SAMPLE_DIM,)!r}, "
                f"got {self.sample_dims!r}."
            )
        missing = [d for d in self.sample_dims if d not in self.dataset.dims]
        if missing:
            raise ValueError(
                f"dataset is missing sample_dims {missing!r}; "
                f"found dims {tuple(self.dataset.dims)!r}."
            )

    @property
    def n_samples(self) -> int:
        return int(np.prod([self.dataset.sizes[d] for d in self.sample_dims]))

    @property
    def n_chains(self) -> int | None:
        if self.sample_dims == C.MCMC_DIMS:
            return int(self.dataset.sizes[C.CHAIN_DIM])
        return None

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(str(v) for v in self.dataset.data_vars)

    def stacked(self) -> xr.Dataset:
        """Return dataset with a single leading ``'sample'`` dimension."""
        return stack_samples(self.dataset, self.sample_dims)

    def __getitem__(self, name: str) -> xr.DataArray:
        return self.dataset[name]


def as_belief(
    obj: Any,
    *,
    group: str | None = None,
    vars: Sequence[str] | None = None,
) -> Belief:
    """Coerce a supported posterior container into a :class:`Belief`.

    Supports ``Belief``, ``xarray.DataTree`` (ArviZ 1.x), duck-typed ArviZ 0.x
    ``InferenceData``, ``xarray.Dataset``, ``xarray.DataArray``, mappings of
    arrays, and any DataFrame supported by Narwhals (Polars, Pandas, PyArrow).
    """
    if isinstance(obj, Belief):
        if group is not None:
            raise ValueError("`group` is not supported when passing a Belief.")
        if vars is None:
            return obj
        ds, dims = normalise_dataset(obj.dataset, vars=vars)
        return Belief(dataset=ds, sample_dims=dims)

    ds = _extract_dataset(obj, group=group)
    normalised, sample_dims = normalise_dataset(ds, vars=vars)
    return Belief(dataset=normalised, sample_dims=sample_dims)


@singledispatch
def _extract_dataset(obj: Any, *, group: str | None) -> xr.Dataset:
    """Dispatch upstream containers to an ``xarray.Dataset``."""
    # Narwhals-backed DataFrame (Polars, Pandas, PyArrow, DuckDB, ...)
    frame = nw.from_native(obj, eager_only=True, pass_through=True)
    if isinstance(frame, nw.DataFrame):
        if group is not None:
            raise ValueError("`group` is not supported for a DataFrame.")
        return _from_mapping({col: frame[col].to_numpy() for col in frame.columns})

    # Duck-typed ArviZ 0.x InferenceData (zero `arviz` import)
    if callable(getattr(obj, "groups", None)):
        return _from_inferencedata(obj, group=group)

    raise TypeError(
        f"Unsupported belief type {type(obj).__name__!r}. Pass a Belief, "
        "xarray Dataset/DataTree, ArviZ InferenceData, dict, or DataFrame."
    )


@_extract_dataset.register(xr.DataTree)
def _from_datatree(tree: xr.DataTree, *, group: str | None) -> xr.Dataset:
    if group is not None:
        if group not in tree.children:
            raise KeyError(
                f"DataTree has no group {group!r}. "
                f"Available groups: {sorted(tree.children)}."
            )
        return tree[group].to_dataset()

    if tree.has_data:
        return tree.to_dataset()

    children = sorted(tree.children)
    if C.DEFAULT_GROUP in tree.children:
        return tree[C.DEFAULT_GROUP].to_dataset()
    if len(children) == 1:
        return tree[children[0]].to_dataset()
    raise ValueError(
        f"Ambiguous DataTree without a {C.DEFAULT_GROUP!r} group; pass `group=...`. "
        f"Available groups: {children}."
    )


@_extract_dataset.register(xr.Dataset)
def _from_dataset(ds: xr.Dataset, *, group: str | None) -> xr.Dataset:
    if group is not None:
        raise ValueError("`group` is not supported for an xarray.Dataset.")
    return ds


@_extract_dataset.register(xr.DataArray)
def _from_dataarray(da: xr.DataArray, *, group: str | None) -> xr.Dataset:
    if group is not None:
        raise ValueError("`group` is not supported for an xarray.DataArray.")
    name = str(da.name) if da.name is not None else C.DEFAULT_DATAARRAY_VAR
    return da.to_dataset(name=name)


@_extract_dataset.register(Mapping)
def _from_mapping_dispatch(
    mapping: Mapping[Any, Any], *, group: str | None
) -> xr.Dataset:
    if group is not None:
        raise ValueError("`group` is not supported for a mapping of arrays.")
    return _from_mapping(mapping)


def _from_inferencedata(idata: Any, *, group: str | None) -> xr.Dataset:
    groups = sorted(str(g) for g in idata.groups())
    if group is not None:
        if group not in groups:
            raise KeyError(
                f"InferenceData has no group {group!r}. Available groups: {groups}."
            )
        target = group
    elif C.DEFAULT_GROUP in groups:
        target = C.DEFAULT_GROUP
    elif len(groups) == 1:
        target = groups[0]
    else:
        raise ValueError(
            f"Ambiguous InferenceData without a {C.DEFAULT_GROUP!r} group; "
            f"pass `group=...`. Available groups: {groups}."
        )
    ds = getattr(idata, target)
    if not isinstance(ds, xr.Dataset):
        raise TypeError(
            f"Expected xarray.Dataset for group {target!r}, got {type(ds).__name__!r}."
        )
    return ds


def _from_mapping(mapping: Mapping[Any, Any]) -> xr.Dataset:
    if not mapping:
        raise ValueError("Belief requires at least one variable.")
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    n_samples: int | None = None
    for raw_key, raw_val in mapping.items():
        key = str(raw_key)
        arr = np.asarray(raw_val)
        if arr.ndim == 0:
            raise ValueError(
                f"Variable {key!r} must have at least one dimension (samples)."
            )
        if n_samples is None:
            n_samples = int(arr.shape[0])
        elif arr.shape[0] != n_samples:
            raise ValueError(
                f"Variable {key!r} has {arr.shape[0]} samples, expected {n_samples}."
            )
        dims = (C.SAMPLE_DIM, *(f"{key}_dim_{i}" for i in range(arr.ndim - 1)))
        data_vars[key] = (dims, arr)
    return xr.Dataset(data_vars)
