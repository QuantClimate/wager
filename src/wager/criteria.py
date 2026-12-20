"""Criterion protocol, callable adapter, and risk-aware built-in criteria."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field
from scipy.special import logsumexp

from wager._dims import require_finite
from wager.config import Constants as C
from wager.types import CriterionFn

_SPEC_CONFIG = ConfigDict(frozen=True, extra="forbid")


@runtime_checkable
class Criterion(Protocol):
    """Rule that collapses posterior payoff draws along ``'sample'`` into scores.

    Higher scores are always preferred. Implementations must reduce ``'sample'``
    and preserve all remaining dimensions and coordinates.
    """

    @property
    def name(self) -> str:
        """Human-readable identifier for this criterion."""
        ...

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Score payoffs by reducing ``'sample'`` and preserving other dims."""
        ...


class _CallableCriterion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    label: str
    fn: CriterionFn

    @property
    def name(self) -> str:
        return self.label

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        validated = _validate_payoffs(payoffs)
        result = self.fn(validated)
        if not isinstance(result, xr.DataArray):
            raise TypeError(
                f"Custom criterion {self.label!r} must return an xarray.DataArray, "
                f"got {type(result).__name__!r}."
            )
        require_finite(np.asarray(result.values, dtype=np.float64), self.label)
        return result


def from_callable(
    fn: CriterionFn,
    *,
    name: str | None = None,
) -> Criterion:
    """Wrap a function ``(xr.DataArray) -> xr.DataArray`` as a :class:`Criterion`."""
    if not callable(fn):
        raise TypeError(f"Expected a callable, got {type(fn).__name__!r}.")
    resolved_name = name or getattr(fn, "__name__", C.DEFAULT_CRITERION_NAME)
    return _CallableCriterion(label=resolved_name, fn=fn)


def _validate_payoffs(payoffs: xr.DataArray) -> xr.DataArray:
    if not isinstance(payoffs, xr.DataArray):
        raise TypeError(
            f"payoffs must be an xarray.DataArray, got {type(payoffs).__name__!r}."
        )
    if C.SAMPLE_DIM not in payoffs.dims:
        raise ValueError(
            f"payoffs must include a {C.SAMPLE_DIM!r} dimension; got {payoffs.dims!r}."
        )
    if payoffs.sizes[C.SAMPLE_DIM] == 0:
        raise ValueError("payoffs must contain at least one sample.")
    ordered = payoffs.transpose(C.SAMPLE_DIM, ...).astype(np.float64)
    require_finite(np.asarray(ordered.values), "payoffs")
    return ordered


def _wrap_scores(template: xr.DataArray, values: np.ndarray) -> xr.DataArray:
    out_dims = tuple(d for d in template.dims if d != C.SAMPLE_DIM)
    out_coords = {
        k: v for k, v in template.coords.items() if C.SAMPLE_DIM not in v.dims
    }
    return xr.DataArray(
        np.asarray(values, dtype=np.float64), dims=out_dims, coords=out_coords
    )


class ExpectedValue(BaseModel):
    """Risk-neutral expected payoff criterion."""

    model_config = _SPEC_CONFIG

    @property
    def name(self) -> str:
        return "expected_value"

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        arr = _validate_payoffs(payoffs)
        return arr.mean(dim=C.SAMPLE_DIM)


class CVaR(BaseModel):
    """Conditional Value-at-Risk (Expected Shortfall) on the lower payoff tail."""

    model_config = _SPEC_CONFIG

    alpha: float = Field(
        default=C.DEFAULT_CVAR_ALPHA, gt=0.0, le=1.0, allow_inf_nan=False
    )

    @property
    def name(self) -> str:
        return f"cvar({self.alpha:g})"

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        arr = _validate_payoffs(payoffs)
        data = np.asarray(arr.values, dtype=np.float64)
        n_samples = data.shape[0]
        sorted_data = np.sort(data, axis=0)
        # Exact continuous Rockafellar-Uryasev empirical CVaR over uniform draws
        cutoff = self.alpha * n_samples
        full = int(np.floor(cutoff))
        remainder = cutoff - full
        total = np.sum(sorted_data[:full], axis=0)
        if remainder > 0.0 and full < n_samples:
            total = total + remainder * sorted_data[full]
        return _wrap_scores(arr, total / cutoff)


class MeanCVaR(BaseModel):
    """Convex risk-return blend ``(1 - w) * ExpectedValue + w * CVaR(alpha)``."""

    model_config = _SPEC_CONFIG

    alpha: float = Field(
        default=C.DEFAULT_CVAR_ALPHA, gt=0.0, le=1.0, allow_inf_nan=False
    )
    risk_weight: float = Field(
        default=C.DEFAULT_RISK_WEIGHT, ge=0.0, le=1.0, allow_inf_nan=False
    )

    @property
    def name(self) -> str:
        return f"mean_cvar({self.alpha:g}, w={self.risk_weight:g})"

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        arr = _validate_payoffs(payoffs)
        ev = ExpectedValue().score(arr)
        tail = CVaR(alpha=self.alpha).score(arr)
        return (1.0 - self.risk_weight) * ev + self.risk_weight * tail


class CARA(BaseModel):
    """Constant Absolute Risk Aversion (exponential) Certainty Equivalent.

    Returns ``-(1 / gamma) * log(E[exp(-gamma * payoff)])`` in outcome units,
    reducing smoothly to :class:`ExpectedValue` when ``risk_aversion == 0``.
    """

    model_config = _SPEC_CONFIG

    risk_aversion: float = Field(ge=0.0, allow_inf_nan=False)

    @classmethod
    def from_risk_tolerance(cls, *, tolerance: float) -> CARA:
        """Construct CARA from risk tolerance ``T = 1 / risk_aversion``."""
        if tolerance <= 0.0 or not np.isfinite(tolerance):
            raise ValueError(f"tolerance must be finite and > 0, got {tolerance}.")
        return cls(risk_aversion=1.0 / tolerance)

    @property
    def name(self) -> str:
        return f"cara({self.risk_aversion:g})"

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        arr = _validate_payoffs(payoffs)
        if self.risk_aversion == 0.0:
            return arr.mean(dim=C.SAMPLE_DIM)
        data = np.asarray(arr.values, dtype=np.float64)
        n_samples = data.shape[0]
        scaled = -self.risk_aversion * data
        ce = -(logsumexp(scaled, axis=0) - np.log(n_samples)) / self.risk_aversion
        return _wrap_scores(arr, ce)
