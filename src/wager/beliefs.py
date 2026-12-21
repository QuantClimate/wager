"""xarray-backed Belief container and typed ingestion constructors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self, runtime_checkable

import narwhals as nw
import numpy as np
import xarray as xr
from narwhals.typing import IntoDataFrame
from pydantic import ConfigDict, validate_call

from wager._dims import normalise_dataset, stack_samples
from wager.config import Constants as C

_BOUNDARY_CONFIG = ConfigDict(arbitrary_types_allowed=True)


@runtime_checkable
class InferenceDataLike(Protocol):
    """Structural protocol for ArviZ 0.x ``InferenceData`` without ``arviz``."""

    def groups(self) -> Sequence[str]:
        """Return available group names exposed as dataset attributes."""
        ...


@dataclass(frozen=True)
class Belief:
    """Distribution over uncertain states backed by an ``xarray.Dataset``.

    In Bayesian decision theory, a *belief* represents the decision-maker's
    current uncertainty over unknown states—typically posterior or
    posterior-predictive draws from a probabilistic model, though prior draws,
    ensemble forecasts, or simulation samples work identically. Preserves
    ``('chain', 'draw')`` dimensions on MCMC inputs and uses ``('sample',)`` on
    flat arrays or tables, keeping all trailing domain coordinates intact.
    Construct via the explicit classmethods :meth:`from_dataset`,
    :meth:`from_dataarray`, :meth:`from_datatree`, :meth:`from_inferencedata`,
    :meth:`from_mapping`, or :meth:`from_dataframe`.

    Attributes:
        dataset: Normalised ``xarray.Dataset`` with leading ``sample_dims`` and
            numeric data variables.
        sample_dims: Canonical sample dimensions, either ``('chain', 'draw')``
            for MCMC inputs or ``('sample',)`` for flat inputs.
    """

    __pydantic_config__ = _BOUNDARY_CONFIG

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

    @classmethod
    @validate_call(config=_BOUNDARY_CONFIG)
    def from_dataset(
        cls,
        ds: xr.Dataset,
        *,
        vars: Sequence[str] | None = None,
    ) -> Self:
        """Construct a :class:`Belief` from an ``xarray.Dataset``.

        Args:
            ds: Dataset containing numeric variables with ``('chain', 'draw')``,
                ``('sample',)``, or ``('draw',)`` sample dimensions.
            vars: Optional subset of variable names to retain.

        Returns:
            A normalised :class:`Belief` instance.

        Raises:
            KeyError: If any name in ``vars`` is absent from ``ds``.
            ValueError: If ``ds`` has no variables, lacks valid sample
                dimensions, or contains non-numeric variables.
        """
        normalised, sample_dims = normalise_dataset(ds, vars=vars)
        return cls(dataset=normalised, sample_dims=sample_dims)

    @classmethod
    @validate_call(config=_BOUNDARY_CONFIG)
    def from_dataarray(
        cls,
        da: xr.DataArray,
        *,
        name: str | None = None,
    ) -> Self:
        """Construct a single-variable :class:`Belief` from an ``xarray.DataArray``.

        Args:
            da: Numeric ``xarray.DataArray`` with valid sample dimensions.
            name: Optional variable name. Defaults to ``da.name`` or
                ``'value'`` when unnamed.

        Returns:
            A single-variable :class:`Belief` instance.
        """
        var_name = (
            name
            if name is not None
            else (str(da.name) if da.name is not None else C.DEFAULT_DATAARRAY_VAR)
        )
        return cls.from_dataset(da.to_dataset(name=var_name))

    @classmethod
    @validate_call(config=_BOUNDARY_CONFIG)
    def from_datatree(
        cls,
        tree: xr.DataTree,
        *,
        group: str | None = None,
        vars: Sequence[str] | None = None,
    ) -> Self:
        """Construct a :class:`Belief` from an ArviZ 1.x ``xarray.DataTree``.

        Args:
            tree: ``xarray.DataTree`` holding one or more groups.
            group: Optional group name to extract. Defaults to ``'posterior'``
                when present, or the sole child group.
            vars: Optional subset of variable names to retain.

        Returns:
            A normalised :class:`Belief` extracted from the selected group.

        Raises:
            KeyError: If ``group`` is not found in ``tree``.
            ValueError: If multiple groups exist without ``'posterior'`` and
                ``group`` is omitted.
        """
        if group is None and tree.has_data:
            return cls.from_dataset(tree.to_dataset(), vars=vars)
        target = _resolve_group_name(
            sorted(tree.children), group=group, kind="DataTree"
        )
        return cls.from_dataset(tree[target].to_dataset(), vars=vars)

    @classmethod
    @validate_call(config=_BOUNDARY_CONFIG)
    def from_inferencedata(
        cls,
        idata: InferenceDataLike,
        *,
        group: str | None = None,
        vars: Sequence[str] | None = None,
    ) -> Self:
        """Construct a :class:`Belief` from a duck-typed ArviZ 0.x ``InferenceData``.

        Args:
            idata: Object implementing :class:`InferenceDataLike` via a
                ``groups()`` method whose group attributes are ``xarray.Dataset``
                instances.
            group: Optional group name to extract. Defaults to ``'posterior'``
                when present, or the sole available group.
            vars: Optional subset of variable names to retain.

        Returns:
            A normalised :class:`Belief` extracted from the selected group.

        Raises:
            KeyError: If ``group`` is not found in ``idata``.
            TypeError: If the selected group attribute is not an
                ``xarray.Dataset``.
            ValueError: If group selection is ambiguous.
        """
        groups = sorted(str(g) for g in idata.groups())
        target = _resolve_group_name(groups, group=group, kind="InferenceData")
        ds = getattr(idata, target)
        if not isinstance(ds, xr.Dataset):
            raise TypeError(
                f"Expected xarray.Dataset for group {target!r}, "
                f"got {type(ds).__name__!r}."
            )
        return cls.from_dataset(ds, vars=vars)

    @classmethod
    @validate_call(config=_BOUNDARY_CONFIG)
    def from_mapping(
        cls,
        mapping: Mapping[Any, Any],
        *,
        vars: Sequence[str] | None = None,
    ) -> Self:
        """Construct a :class:`Belief` from a mapping of variable names to arrays.

        Args:
            mapping: Mapping from variable names to array-like draws sharing
                the same leading sample axis length.
            vars: Optional subset of variable names to retain.

        Returns:
            A flat ``('sample',)``-indexed :class:`Belief` instance.

        Raises:
            ValueError: If ``mapping`` is empty, any array is scalar, or sample
                counts differ across variables.
        """
        return cls.from_dataset(_mapping_to_dataset(mapping), vars=vars)

    @classmethod
    def from_dataframe(
        cls,
        frame: IntoDataFrame,
        *,
        vars: Sequence[str] | None = None,
    ) -> Self:
        """Construct a :class:`Belief` from any Narwhals-supported DataFrame.

        Args:
            frame: Eager DataFrame such as pandas, Polars, or PyArrow where
                each row is a posterior draw and each column is a variable.
            vars: Optional subset of column names to retain.

        Returns:
            A flat ``('sample',)``-indexed :class:`Belief` instance.
        """
        nw_frame = nw.from_native(frame, eager_only=True)
        return cls.from_mapping(
            {col: nw_frame[col].to_numpy() for col in nw_frame.columns},
            vars=vars,
        )

    def select(self, vars: Sequence[str]) -> Belief:
        """Return a new :class:`Belief` restricted to the requested variables.

        Args:
            vars: Sequence of variable names to keep.

        Returns:
            A new :class:`Belief` containing only ``vars``.

        Raises:
            KeyError: If any requested variable is absent.
        """
        return Belief.from_dataset(self.dataset, vars=vars)

    @property
    def n_samples(self) -> int:
        """Total number of posterior draws across all sample dimensions."""
        return int(np.prod([self.dataset.sizes[d] for d in self.sample_dims]))

    @property
    def n_chains(self) -> int | None:
        """Number of MCMC chains, or ``None`` for flat ``('sample',)`` beliefs."""
        if self.sample_dims == C.MCMC_DIMS:
            return int(self.dataset.sizes[C.CHAIN_DIM])
        return None

    @property
    def variables(self) -> tuple[str, ...]:
        """Tuple of variable names stored in this belief."""
        return tuple(str(v) for v in self.dataset.data_vars)

    def stacked(self) -> xr.Dataset:
        """Return dataset with a single leading ``'sample'`` dimension.

        Returns:
            An ``xarray.Dataset`` whose leading dimension is ``'sample'``.
        """
        return stack_samples(self.dataset, self.sample_dims)

    def __getitem__(self, name: str) -> xr.DataArray:
        return self.dataset[name]


def _resolve_group_name(
    groups: Sequence[str],
    *,
    group: str | None,
    kind: str,
) -> str:
    if group is not None:
        if group not in groups:
            raise KeyError(
                f"{kind} has no group {group!r}. Available groups: {groups}."
            )
        return group
    if C.DEFAULT_GROUP in groups:
        return C.DEFAULT_GROUP
    if len(groups) == 1:
        return groups[0]
    raise ValueError(
        f"Ambiguous {kind} without a {C.DEFAULT_GROUP!r} group; pass `group=...`. "
        f"Available groups: {groups}."
    )


def _mapping_to_dataset(mapping: Mapping[Any, Any]) -> xr.Dataset:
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
