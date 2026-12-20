"""Reference Belief implementations and framework-agnostic adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from wager.protocols import Belief, FloatArray


@dataclass(frozen=True)
class ArrayBelief:
    """In-memory posterior belief backed by NumPy arrays."""

    _draws: dict[str, FloatArray]
    _n_draws: int

    def __init__(self, draws: Mapping[str, Any]) -> None:
        if not draws:
            raise ValueError("Belief requires at least one variable.")

        parsed: dict[str, FloatArray] = {}
        n_draws: int | None = None
        for key, value in draws.items():
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim == 0:
                raise ValueError(
                    f"Variable {key!r} must have at least one dimension (draws)."
                )
            if n_draws is None:
                n_draws = int(arr.shape[0])
            elif arr.shape[0] != n_draws:
                raise ValueError(
                    f"Variable {key!r} has {arr.shape[0]} draws, expected {n_draws}."
                )
            parsed[str(key)] = arr

        assert n_draws is not None
        if n_draws == 0:
            raise ValueError("Belief must contain at least one draw.")

        object.__setattr__(self, "_draws", parsed)
        object.__setattr__(self, "_n_draws", n_draws)

    @property
    def n_draws(self) -> int:
        return self._n_draws

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(self._draws.keys())

    def as_dict(self) -> Mapping[str, FloatArray]:
        return dict(self._draws)


def as_belief(obj: Any) -> Belief:
    """Coerce a supported posterior container into a :class:`Belief`.

    Supports existing ``Belief`` instances, ``dict[str, ArrayLike]``, Polars or
    Pandas DataFrames, and duck-typed ArviZ ``InferenceData`` / ``xarray``
    datasets (flattening leading ``chain`` and ``draw`` axes when present).
    """
    if isinstance(obj, Belief):
        return obj

    if isinstance(obj, Mapping):
        return ArrayBelief(obj)

    # ArviZ InferenceData / xarray DataTree with a posterior group
    if hasattr(obj, "posterior"):
        return _from_xarray_dataset(obj.posterior)

    # xarray Dataset
    if hasattr(obj, "data_vars"):
        return _from_xarray_dataset(obj)

    # Polars / Pandas DataFrame (duck-typed without importing either)
    if hasattr(obj, "columns") and hasattr(obj, "__getitem__"):
        return ArrayBelief({str(col): np.asarray(obj[col]) for col in obj.columns})

    raise TypeError(
        f"Unsupported belief type {type(obj).__name__!r}. "
        "Pass a Belief, dict of arrays, DataFrame, or ArviZ/xarray object."
    )


def _from_xarray_dataset(dataset: Any) -> ArrayBelief:
    draws: dict[str, np.ndarray] = {}
    for name, data_array in dataset.data_vars.items():
        arr = np.asarray(data_array.values, dtype=np.float64)
        dims = getattr(data_array, "dims", ())
        if len(dims) >= 2 and dims[0] == "chain" and dims[1] == "draw":
            arr = arr.reshape((-1, *arr.shape[2:]))
        draws[str(name)] = arr
    return ArrayBelief(draws)
