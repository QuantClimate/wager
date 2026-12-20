"""Shared type variables and aliases for wager."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import numpy as np
import xarray as xr
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
XArrayT = TypeVar("XArrayT", xr.Dataset, xr.DataArray)
CriterionFn = Callable[[xr.DataArray], xr.DataArray]

__all__ = ["CriterionFn", "FloatArray", "XArrayT"]
