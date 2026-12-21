"""Criterion protocol, callable adapter, and risk-aware built-in criteria."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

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
        """Score payoffs by reducing ``'sample'`` and preserving other dims.

        Args:
            payoffs: Canonical higher-is-better payoff ``xarray.DataArray``
                containing a ``'sample'`` dimension.

        Returns:
            ``xarray.DataArray`` of scores with ``'sample'`` reduced.
        """
        ...


@runtime_checkable
class DifferentiableCriterion(Criterion, Protocol):
    """Criterion exposing an analytical per-sample influence function.

    Criteria implementing :meth:`influence` receive exact chain-aware
    influence-function MCSE and split-chain ESS rather than falling back to
    paired block bootstrap.
    """

    def influence(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return per-sample influence values preserving ``payoffs`` dims.

        Args:
            payoffs: Canonical higher-is-better payoff ``xarray.DataArray``
                containing a ``'sample'`` dimension.

        Returns:
            Zero-mean per-sample influence ``xarray.DataArray`` matching the
            dimensions and coordinates of ``payoffs``.
        """
        ...


@runtime_checkable
class CashInvariantCriterion(Criterion, Protocol):
    """Criterion satisfying cash (translation) invariance: ``rho(Y + c) = rho(Y) + c``.

    Cash invariance guarantees that ``rho(max_a Y_a) - max_a rho(Y_a)`` is an
    exact willingness to pay for perfect information in outcome units.
    """

    @property
    def is_cash_invariant(self) -> Literal[True]:
        """Return ``True`` to attest translation invariance in outcome units."""
        ...


@runtime_checkable
class LossFramedCriterion(Criterion, Protocol):
    """Criterion with custom canonical adaptation under positive-loss framing.

    By default, positive-loss decisions negate losses into canonical payoffs,
    evaluate ``criterion.score(-losses)``, and negate the resulting scores back
    to positive loss units. Criteria whose scores are not in outcome units (such
    as probabilities in ``[0, 1]``) implement this protocol to provide the
    canonical higher-is-better criterion on ``-losses`` and the monotone map
    from canonical scores to native lower-is-better loss scores.
    """

    def canonical_for_loss(self) -> Criterion:
        """Return the canonical higher-is-better criterion for negated losses."""
        ...

    def to_loss_score(self, canonical_scores: xr.DataArray) -> xr.DataArray:
        """Map canonical scores on negated losses to native lower-is-better scores."""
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
    """Wrap a callable as a :class:`Criterion`.

    Wrapped criteria use paired block-bootstrap uncertainty because no
    analytical influence function is attached, and are not marked
    cash-invariant.

    Args:
        fn: Callable accepting an ``xarray.DataArray`` with a ``'sample'``
            dimension and returning an ``xarray.DataArray`` with ``'sample'``
            reduced.
        name: Optional human-readable label. Defaults to ``fn.__name__`` or
            ``'custom'``.

    Returns:
        An immutable :class:`Criterion` wrapping ``fn``.

    Raises:
        TypeError: If ``fn`` is not callable.
    """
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
    """Risk-neutral expected payoff criterion.

    Computes the sample mean along ``'sample'``. Implements
    :class:`DifferentiableCriterion` and :class:`CashInvariantCriterion`.
    """

    model_config = _SPEC_CONFIG

    @property
    def name(self) -> str:
        """Return ``'expected_value'``."""
        return C.EXPECTED_VALUE_NAME

    @property
    def is_cash_invariant(self) -> Literal[True]:
        """Attest cash invariance of the expectation operator."""
        return True

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return empirical mean payoff along ``'sample'``.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            ``xarray.DataArray`` of mean payoffs with ``'sample'`` reduced.
        """
        arr = _validate_payoffs(payoffs)
        return arr.mean(dim=C.SAMPLE_DIM)

    def influence(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return centred payoffs ``Y - E[Y]`` as the analytical influence.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            Per-sample influence ``xarray.DataArray`` matching ``payoffs``.
        """
        arr = _validate_payoffs(payoffs)
        return arr - arr.mean(dim=C.SAMPLE_DIM)


class CVaR(BaseModel):
    """Conditional Value-at-Risk, or Expected Shortfall, on the lower payoff tail.

    Evaluates the continuous Rockafellar-Uryasev empirical CVaR over the worst
    ``alpha`` fraction of draws. Under positive-loss framing on
    :class:`Decision`, reports the average loss across the worst ``alpha`` tail.
    Implements :class:`DifferentiableCriterion` and
    :class:`CashInvariantCriterion`.

    Attributes:
        alpha: Lower-tail probability level in ``(0, 1]``. Defaults to
            ``0.05``.
    """

    model_config = _SPEC_CONFIG

    alpha: float = Field(
        default=C.DEFAULT_CVAR_ALPHA, gt=0.0, le=1.0, allow_inf_nan=False
    )

    @property
    def name(self) -> str:
        """Return ``'cvar(<alpha>)'``."""
        return f"cvar({self.alpha:g})"

    @property
    def is_cash_invariant(self) -> Literal[True]:
        """Attest cash invariance of CVaR."""
        return True

    def _cvar_and_quantile(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_samples = data.shape[0]
        sorted_data = np.sort(data, axis=0)
        # Exact continuous Rockafellar-Uryasev empirical CVaR over uniform draws
        cutoff = self.alpha * n_samples
        full = int(np.floor(cutoff))
        remainder = cutoff - full
        total = np.sum(sorted_data[:full], axis=0)
        if remainder > 0.0 and full < n_samples:
            total = total + remainder * sorted_data[full]
        cvar = total / cutoff
        q_alpha = sorted_data[min(full, n_samples - 1)]
        return cvar, q_alpha

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return lower-tail ``CVaR(alpha)`` along ``'sample'``.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            ``xarray.DataArray`` of lower-tail CVaR scores.
        """
        arr = _validate_payoffs(payoffs)
        cvar, _ = self._cvar_and_quantile(np.asarray(arr.values, dtype=np.float64))
        return _wrap_scores(arr, cvar)

    def influence(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return analytical Rockafellar-Uryasev influence function values.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            Per-sample influence ``xarray.DataArray`` matching ``payoffs``.
        """
        arr = _validate_payoffs(payoffs)
        data = np.asarray(arr.values, dtype=np.float64)
        cvar, q_alpha = self._cvar_and_quantile(data)
        psi = q_alpha + np.minimum(data - q_alpha, 0.0) / self.alpha - cvar
        return xr.DataArray(psi, dims=arr.dims, coords=arr.coords)


class MeanCVaR(BaseModel):
    """Convex risk-return blend ``(1 - w) * ExpectedValue + w * CVaR(alpha)``.

    Implements :class:`DifferentiableCriterion` and
    :class:`CashInvariantCriterion`.

    Attributes:
        alpha: Lower-tail probability level in ``(0, 1]`` for the CVaR term.
            Defaults to ``0.05``.
        risk_weight: Convex weight ``w`` in ``[0, 1]`` placed on the CVaR term.
            ``0`` reduces to :class:`ExpectedValue` and ``1`` reduces to
            :class:`CVaR`. Defaults to ``0.5``.
    """

    model_config = _SPEC_CONFIG

    alpha: float = Field(
        default=C.DEFAULT_CVAR_ALPHA, gt=0.0, le=1.0, allow_inf_nan=False
    )
    risk_weight: float = Field(
        default=C.DEFAULT_RISK_WEIGHT, ge=0.0, le=1.0, allow_inf_nan=False
    )

    @property
    def name(self) -> str:
        """Return ``'mean_cvar(<alpha>, w=<risk_weight>)'``."""
        return f"mean_cvar({self.alpha:g}, w={self.risk_weight:g})"

    @property
    def is_cash_invariant(self) -> Literal[True]:
        """Attest cash invariance of the convex Mean-CVaR blend."""
        return True

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return the convex Mean-CVaR blend along ``'sample'``.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            ``xarray.DataArray`` of blended scores.
        """
        arr = _validate_payoffs(payoffs)
        ev = ExpectedValue().score(arr)
        tail = CVaR(alpha=self.alpha).score(arr)
        return (1.0 - self.risk_weight) * ev + self.risk_weight * tail

    def influence(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return blended analytical influence values.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            Per-sample influence ``xarray.DataArray`` matching ``payoffs``.
        """
        arr = _validate_payoffs(payoffs)
        psi_ev = ExpectedValue().influence(arr)
        psi_cvar = CVaR(alpha=self.alpha).influence(arr)
        return (1.0 - self.risk_weight) * psi_ev + self.risk_weight * psi_cvar


class CARA(BaseModel):
    """Constant Absolute Risk Aversion exponential Certainty Equivalent.

    Returns ``-(1 / gamma) * log(E[exp(-gamma * payoff)])`` in outcome units,
    reducing smoothly to :class:`ExpectedValue` when ``risk_aversion == 0``.
    Implements :class:`DifferentiableCriterion` and
    :class:`CashInvariantCriterion`.

    Attributes:
        risk_aversion: Non-negative Arrow-Pratt absolute risk aversion
            coefficient ``gamma``.
    """

    model_config = _SPEC_CONFIG

    risk_aversion: float = Field(ge=0.0, allow_inf_nan=False)

    @classmethod
    def from_risk_tolerance(cls, *, tolerance: float) -> CARA:
        """Construct CARA from risk tolerance ``T = 1 / risk_aversion``.

        Args:
            tolerance: Strictly positive finite risk tolerance in outcome units.

        Returns:
            A :class:`CARA` criterion with ``risk_aversion = 1 / tolerance``.

        Raises:
            ValueError: If ``tolerance`` is non-positive or non-finite.
        """
        if tolerance <= 0.0 or not np.isfinite(tolerance):
            raise ValueError(f"tolerance must be finite and > 0, got {tolerance}.")
        return cls(risk_aversion=1.0 / tolerance)

    @property
    def name(self) -> str:
        """Return ``'cara(<risk_aversion>)'``."""
        return f"cara({self.risk_aversion:g})"

    @property
    def is_cash_invariant(self) -> Literal[True]:
        """Attest cash invariance of the exponential certainty equivalent."""
        return True

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return the exponential certainty equivalent along ``'sample'``.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            ``xarray.DataArray`` of certainty equivalents in outcome units.
        """
        arr = _validate_payoffs(payoffs)
        if self.risk_aversion == 0.0:
            return arr.mean(dim=C.SAMPLE_DIM)
        data = np.asarray(arr.values, dtype=np.float64)
        n_samples = data.shape[0]
        scaled = -self.risk_aversion * data
        ce = -(logsumexp(scaled, axis=0) - np.log(n_samples)) / self.risk_aversion
        return _wrap_scores(arr, ce)

    def influence(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return analytical delta-method influence values for CARA.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            Per-sample influence ``xarray.DataArray`` matching ``payoffs``.
        """
        arr = _validate_payoffs(payoffs)
        if self.risk_aversion == 0.0:
            return arr - arr.mean(dim=C.SAMPLE_DIM)
        data = np.asarray(arr.values, dtype=np.float64)
        gamma = self.risk_aversion
        scaled = -gamma * data
        log_mean = logsumexp(scaled, axis=0, keepdims=True) - np.log(data.shape[0])
        ratio = np.exp(scaled - log_mean)
        return xr.DataArray(-(ratio - 1.0) / gamma, dims=arr.dims, coords=arr.coords)


class ThresholdProbability(BaseModel):
    """Empirical probability of attaining or breaching a threshold.

    Under canonical payoff framing with ``sense="maximise"``, scores report the
    attainment probability ``P(payoff >= threshold)`` in ``[0, 1]`` where higher
    is better. Under positive-loss framing with ``sense="minimise"``, scores
    report the breach probability ``P(loss > threshold)`` in ``[0, 1]`` where
    lower is better. Implements :class:`DifferentiableCriterion` and
    :class:`LossFramedCriterion`, and is not cash-invariant.

    Attributes:
        threshold: Finite outcome threshold in the decision's native payoff or
            positive-loss units. Defaults to ``0.0``.
    """

    model_config = _SPEC_CONFIG

    threshold: float = Field(default=C.DEFAULT_THRESHOLD, allow_inf_nan=False)

    @property
    def name(self) -> str:
        """Return ``'threshold_prob(<threshold>)'``."""
        return f"threshold_prob({self.threshold:g})"

    def score(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return empirical attainment probability ``P(payoff >= threshold)``.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            ``xarray.DataArray`` of empirical probabilities in ``[0, 1]``.
        """
        arr = _validate_payoffs(payoffs)
        indicators = (arr >= self.threshold).astype(np.float64)
        return indicators.mean(dim=C.SAMPLE_DIM)

    def influence(self, payoffs: xr.DataArray) -> xr.DataArray:
        """Return centred indicator influence values ``1(Y >= t) - p_hat``.

        Args:
            payoffs: Canonical payoff ``xarray.DataArray`` with a ``'sample'``
                dimension.

        Returns:
            Per-sample influence ``xarray.DataArray`` matching ``payoffs``.
        """
        arr = _validate_payoffs(payoffs)
        indicators = (arr >= self.threshold).astype(np.float64)
        return indicators - indicators.mean(dim=C.SAMPLE_DIM)

    def canonical_for_loss(self) -> ThresholdProbability:
        """Return canonical non-breach probability ``P(-loss >= -threshold)``.

        Returns:
            A :class:`ThresholdProbability` evaluated at ``-threshold``.
        """
        negated = 0.0 if self.threshold == 0.0 else -self.threshold
        return ThresholdProbability(threshold=negated)

    def to_loss_score(self, canonical_scores: xr.DataArray) -> xr.DataArray:
        """Map non-breach probability ``P(loss <= t)`` to ``P(loss > t)``.

        Args:
            canonical_scores: Attainment probabilities evaluated on negated
                losses.

        Returns:
            Exceedance probabilities ``1 - canonical_scores`` in ``[0, 1]``.
        """
        return 1.0 - canonical_scores
