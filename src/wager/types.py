"""Shared type variables and aliases for wager."""

from __future__ import annotations

from typing import TypeVar

import xarray as xr

XArrayT = TypeVar("XArrayT", xr.Dataset, xr.DataArray)

__all__ = ["XArrayT"]
