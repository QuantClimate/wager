"""Shared type variables and aliases for wager."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal, TypeVar

import numpy as np
import xarray as xr
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
XArrayT = TypeVar("XArrayT", xr.Dataset, xr.DataArray)
CriterionFn = Callable[[xr.DataArray], xr.DataArray]
OutcomeFn = Callable[[Any, xr.Dataset], Any]
PrecomputedOutcomes = xr.DataArray | Mapping[Any, Any]
StudyData = xr.DataArray | xr.Dataset | np.ndarray
StudySimulator = Callable[[xr.Dataset, np.random.Generator], StudyData]
Sense = Literal["maximise", "minimise"]

__all__ = [
    "CriterionFn",
    "FloatArray",
    "OutcomeFn",
    "PrecomputedOutcomes",
    "Sense",
    "StudyData",
    "StudySimulator",
    "XArrayT",
]
