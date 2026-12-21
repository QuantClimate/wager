"""Value of Information estimators."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rich.console import Console, ConsoleOptions, RenderResult

from wager._dims import require_finite, stack_samples
from wager._display import (
    build_evpi_renderable,
    build_evppi_renderable,
    format_evpi_html,
    format_evppi_html,
    render_plain,
)
from wager._uncertainty import paired_diff_uncertainty, split_ess_and_mcse
from wager.beliefs import Belief
from wager.config import Constants as C
from wager.criteria import CashInvariantCriterion, Criterion, ExpectedValue
from wager.smoothers import PenalisedSpline, Smoother
from wager.types import Sense


def _validate_ess_value(v: float) -> float:
    if math.isnan(v):
        return v
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"ess must be finite and > 0 (or NaN), got {v}.")
    return v


class EVPIResult(BaseModel):
    """Value of Perfect Information estimate under a cash-invariant criterion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    criterion: str = C.EXPECTED_VALUE_NAME
    sense: Sense
    value: float = Field(ge=0.0, allow_inf_nan=False)
    mc_se: float = Field(ge=0.0, allow_inf_nan=False)
    ess: float
    current_score: float = Field(allow_inf_nan=False)
    perfect_info_score: float = Field(allow_inf_nan=False)

    @field_validator("ess")
    @classmethod
    def _validate_ess(cls, v: float) -> float:
        return _validate_ess_value(v)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield build_evpi_renderable(self)

    def __str__(self) -> str:
        return render_plain(build_evpi_renderable(self))

    def _repr_html_(self) -> str:
        return format_evpi_html(self)


def evpi(
    payoffs: xr.DataArray,
    *,
    sample_dims: tuple[str, ...],
    sense: Sense = "maximise",
    criterion: Criterion | None = None,
) -> EVPIResult:
    """Compute Value of Perfect Information from canonical payoffs."""
    active: Criterion = ExpectedValue() if criterion is None else criterion
    if not (
        isinstance(active, CashInvariantCriterion) and active.is_cash_invariant is True
    ):
        raise TypeError(
            f"Criterion {active.name!r} is not cash-invariant; "
            "perfect-information value rho(max_a Y_a) - max_a rho(Y_a) is only "
            "well-defined in outcome units for cash-invariant criteria "
            "(such as ExpectedValue, CVaR, MeanCVaR, or CARA)."
        )

    stacked = stack_samples(payoffs, sample_dims)
    canonical_scores = active.score(stacked)
    if canonical_scores.dims != (C.ACTION_DIM,):
        raise ValueError(
            f"Criterion {active.name!r} returned dims {canonical_scores.dims!r}, "
            f"expected ({C.ACTION_DIM!r},)."
        )
    canon_vals = np.asarray(canonical_scores.values, dtype=np.float64)
    require_finite(canon_vals, f"Scores from {active.name!r}")

    best_idx = int(np.argmax(canon_vals))
    best_canon = float(canon_vals[best_idx])

    best_action_draws = payoffs.isel({C.ACTION_DIM: best_idx}, drop=True)
    best_per_draw = payoffs.max(dim=C.ACTION_DIM)
    paired_payoffs = xr.concat(
        [best_action_draws, best_per_draw],
        dim=xr.DataArray(
            ["current", "perfect_info"], dims=(C.ACTION_DIM,), name=C.ACTION_DIM
        ),
    ).transpose(*sample_dims, C.ACTION_DIM)

    paired_scores = active.score(stack_samples(paired_payoffs, sample_dims))
    perf_canon = float(paired_scores.isel({C.ACTION_DIM: 1}).values)
    require_finite(np.array([perf_canon]), f"Perfect-info score from {active.name!r}")

    raw_value = perf_canon - best_canon
    scale = max(1.0, abs(perf_canon), abs(best_canon))
    value = 0.0 if -1e-12 * scale <= raw_value < 0.0 else raw_value

    ess, mc_se = paired_diff_uncertainty(active, paired_payoffs, sample_dims)

    sign = 1.0 if sense == "maximise" else -1.0
    return EVPIResult(
        criterion=active.name,
        sense=sense,
        value=value,
        mc_se=mc_se,
        ess=ess,
        current_score=float(sign * best_canon),
        perfect_info_score=float(sign * perf_canon),
    )


@dataclass(frozen=True)
class CrossFitEstimate:
    """Out-of-fold cross-fitted conditional-expectation VoI estimate."""

    sense: Sense
    smoother: str
    value: float
    mc_se: float
    ess: float
    current_score: float
    info_score: float
    r_squared: xr.DataArray
    n_folds: int


def _build_folds(
    sample_shape: tuple[int, ...],
    sample_dims: tuple[str, ...],
    n_folds: int,
) -> list[np.ndarray]:
    """Partition stacked sample indices into chain-aware or contiguous folds."""
    n_samples = int(np.prod(sample_shape))
    if n_samples < 4:
        raise ValueError(f"Cross-fitting requires at least 4 samples, got {n_samples}.")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")

    if sample_dims == C.MCMC_DIMS and sample_shape[0] >= 2:
        n_chains, n_draws = sample_shape
        return [
            np.arange(c * n_draws, (c + 1) * n_draws, dtype=np.intp)
            for c in range(n_chains)
        ]

    effective_folds = min(n_folds, n_samples // 2)
    return [
        np.asarray(chunk, dtype=np.intp)
        for chunk in np.array_split(
            np.arange(n_samples, dtype=np.intp), effective_folds
        )
    ]


def cross_fitted_voi(
    payoffs: xr.DataArray,
    predictors: np.ndarray,
    *,
    sample_dims: tuple[str, ...],
    sense: Sense = "maximise",
    smoother: Smoother | None = None,
    n_folds: int = C.DEFAULT_CV_FOLDS,
) -> CrossFitEstimate:
    """Estimate Value of Information via chain-aware cross-fitted regression.

    Fits ``smoother`` on training folds to estimate ``g_hat(X) = E[Y | X]``,
    selects the out-of-fold policy ``a_hat(X) = argmax_a g_hat_a(X)``, and
    evaluates the realised paired gain ``Y_{s, a_hat(X_s)} - Y_{s, a*}`` on
    held-out draws. The resulting estimate is left unclamped so zero-information
    predictors remain unbiased alongside their MCSE.
    """
    active: Smoother = PenalisedSpline() if smoother is None else smoother
    if not isinstance(active, Smoother):
        raise TypeError(
            f"smoother must implement the Smoother protocol, "
            f"got {type(active).__name__!r}."
        )

    stacked = stack_samples(payoffs, sample_dims)
    y_mat = np.asarray(
        stacked.transpose(C.SAMPLE_DIM, C.ACTION_DIM).values, dtype=np.float64
    )
    n_samples, n_actions = y_mat.shape

    x_mat = np.asarray(predictors, dtype=np.float64)
    if x_mat.ndim == 1:
        x_mat = x_mat[:, np.newaxis]
    if x_mat.ndim != 2 or x_mat.shape[0] != n_samples or x_mat.shape[1] == 0:
        raise ValueError(
            f"predictors must have shape ({n_samples}, n_features) with "
            f"n_features >= 1; got {x_mat.shape}."
        )
    require_finite(x_mat, "predictors")
    require_finite(y_mat, "payoffs")

    sample_shape = tuple(payoffs.sizes[d] for d in sample_dims)
    folds = _build_folds(sample_shape, sample_dims, n_folds)

    all_idx = np.arange(n_samples, dtype=np.intp)
    g_hat = np.empty((n_samples, n_actions), dtype=np.float64)
    for test_idx in folds:
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]

        pred = np.asarray(
            active.fit_predict(x_mat[train_idx], y_mat[train_idx], x_mat[test_idx]),
            dtype=np.float64,
        )
        expected_shape = (test_idx.size, n_actions)
        if pred.shape != expected_shape:
            raise ValueError(
                f"Smoother {active.name!r} returned shape {pred.shape}, "
                f"expected {expected_shape}."
            )
        require_finite(pred, f"Predictions from {active.name!r}")
        g_hat[test_idx] = pred

    expected_by_action = np.mean(y_mat, axis=0)
    best_idx = int(np.argmax(expected_by_action))
    policy_idx = np.argmax(g_hat, axis=1)

    y_info = y_mat[all_idx, policy_idx]
    paired_gain = y_info - y_mat[:, best_idx]

    value = float(np.mean(paired_gain))
    ess, mc_se = split_ess_and_mcse(paired_gain.reshape(sample_shape))

    ss_res = np.sum((y_mat - g_hat) ** 2, axis=0)
    ss_tot = np.sum((y_mat - expected_by_action[np.newaxis, :]) ** 2, axis=0)
    r2_vals = np.where(
        ss_tot > 0.0, 1.0 - ss_res / np.where(ss_tot > 0.0, ss_tot, 1.0), np.nan
    )
    r_squared = xr.DataArray(
        r2_vals,
        dims=(C.ACTION_DIM,),
        coords={C.ACTION_DIM: payoffs.coords[C.ACTION_DIM]},
    )

    sign = 1.0 if sense == "maximise" else -1.0
    return CrossFitEstimate(
        sense=sense,
        smoother=active.name,
        value=value,
        mc_se=mc_se,
        ess=ess,
        current_score=float(sign * expected_by_action[best_idx]),
        info_score=float(sign * np.mean(y_info)),
        r_squared=r_squared,
        n_folds=len(folds),
    )


class EVPPIResult(BaseModel):
    """Expected Value of Partial Perfect Information estimate.

    Estimated via chain-aware cross-fitted conditional-expectation regression
    following Strong, Oakley, and Brennan (2014). The point estimate ``value``
    is intentionally left unclamped so zero-information parameters remain
    unbiased alongside ``mc_se``.

    Attributes:
        params: Belief parameter names whose uncertainty is resolved.
        sense: Decision optimisation direction (``"maximise"`` for payoffs,
            ``"minimise"`` for positive losses).
        smoother: Human-readable identifier of the :class:`Smoother` used to
            estimate conditional expectations.
        value: Unclamped cross-fitted EVPPI estimate in native outcome units
            (positive values indicate gain from learning ``params``).
        mc_se: Paired Monte Carlo standard error of ``value``, accounting for
            MCMC chain autocorrelation when present.
        ess: Split-chain effective sample size supporting ``value`` (or ``NaN``
            when unavailable).
        current_score: Expected outcome of the optimal action under current
            uncertainty, in native payoff or positive-loss units.
        partial_info_score: Expected outcome under the out-of-fold policy that
            observes ``params`` before acting, in native units.
        r_squared: Out-of-fold coefficient of determination per action
            (``dims=("action",)``); ``NaN`` for deterministic/constant actions.
        n_folds: Number of cross-fitting folds used (equals ``n_chains`` for
            multi-chain MCMC beliefs).
        n_features: Total scalar predictor columns extracted from ``params``
            after flattening any trailing domain coordinates.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    params: tuple[str, ...]
    sense: Sense
    smoother: str
    value: float = Field(allow_inf_nan=False)
    mc_se: float = Field(ge=0.0, allow_inf_nan=False)
    ess: float
    current_score: float = Field(allow_inf_nan=False)
    partial_info_score: float = Field(allow_inf_nan=False)
    r_squared: xr.DataArray
    n_folds: int = Field(ge=2)
    n_features: int = Field(ge=1)

    @field_validator("ess")
    @classmethod
    def _validate_ess(cls, v: float) -> float:
        return _validate_ess_value(v)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield build_evppi_renderable(self)

    def __str__(self) -> str:
        return render_plain(build_evppi_renderable(self))

    def _repr_html_(self) -> str:
        return format_evppi_html(self)


def _extract_belief_predictors(
    belief: Belief,
    params: str | Sequence[str],
) -> tuple[tuple[str, ...], np.ndarray]:
    resolved = (params,) if isinstance(params, str) else tuple(params)
    if not resolved:
        raise ValueError("Provide at least one parameter name for `params`.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"Duplicate parameter names in `params`: {resolved!r}.")

    missing = [p for p in resolved if p not in belief.dataset.data_vars]
    if missing:
        raise KeyError(
            f"Parameters {missing!r} not found in Belief. "
            f"Available: {list(belief.variables)}."
        )

    n_samples = belief.n_samples
    cols: list[np.ndarray] = []
    for name in resolved:
        da = stack_samples(belief.dataset[name], belief.sample_dims)
        arr = np.asarray(da.values, dtype=np.float64).reshape(n_samples, -1)
        require_finite(arr, f"Belief parameter {name!r}")
        cols.append(arr)
    return resolved, np.hstack(cols)


def evppi(
    payoffs: xr.DataArray,
    belief: Belief,
    params: str | Sequence[str],
    *,
    sample_dims: tuple[str, ...],
    sense: Sense = "maximise",
    smoother: Smoother | None = None,
    n_folds: int = C.DEFAULT_CV_FOLDS,
) -> EVPPIResult:
    """Compute Expected Value of Partial Perfect Information via cross-fitting.

    Args:
        payoffs: Canonical higher-is-better payoff array with dimensions
            ``(*sample_dims, "action")``.
        belief: :class:`Belief` containing the parameters named in ``params``.
        params: Single parameter name or sequence of parameter names in
            ``belief`` whose uncertainty is resolved before acting.
        sample_dims: Canonical sample dimensions (``("sample",)`` or
            ``("chain", "draw")``).
        sense: Native optimisation direction (``"maximise"`` or
            ``"minimise"``) used to orient reported scores.
        smoother: Conditional-expectation estimator implementing
            :class:`Smoother`. Defaults to :class:`PenalisedSpline`.
        n_folds: Number of contiguous folds for flat or single-chain draws.
            Ignored for multi-chain MCMC draws, which always split by chain.

    Returns:
        An :class:`EVPPIResult` holding the unclamped cross-fitted estimate,
        paired Monte Carlo uncertainty, and per-action out-of-fold ``R²``
        diagnostics.

    Raises:
        ValueError: If ``params`` is empty or contains duplicates, if any
            selected parameter contains non-finite values, or if fewer than 4
            draws are available.
        KeyError: If any name in ``params`` is absent from ``belief``.
        TypeError: If ``smoother`` does not implement :class:`Smoother`.
    """
    resolved_params, predictors = _extract_belief_predictors(belief, params)
    est = cross_fitted_voi(
        payoffs,
        predictors,
        sample_dims=sample_dims,
        sense=sense,
        smoother=smoother,
        n_folds=n_folds,
    )
    return EVPPIResult(
        params=resolved_params,
        sense=est.sense,
        smoother=est.smoother,
        value=est.value,
        mc_se=est.mc_se,
        ess=est.ess,
        current_score=est.current_score,
        partial_info_score=est.info_score,
        r_squared=est.r_squared,
        n_folds=est.n_folds,
        n_features=predictors.shape[1],
    )
