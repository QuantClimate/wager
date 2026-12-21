"""Discrete Bayesian decision composition with native payoff/loss framing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Self

import narwhals as nw
import numpy as np
import xarray as xr
from narwhals.typing import IntoDataFrame
from pydantic import BaseModel, ConfigDict, Field, model_validator, validate_call
from rich.console import Console, ConsoleOptions, RenderResult

from wager._dims import detect_sample_dims, require_finite, stack_samples
from wager._display import (
    build_comparison_renderable,
    build_decision_renderable,
    format_comparison_html,
    format_decision_html,
    render_plain,
)
from wager._uncertainty import criterion_uncertainty
from wager.beliefs import Belief
from wager.config import Constants as C
from wager.criteria import (
    Criterion,
    CVaR,
    ExpectedValue,
    LossFramedCriterion,
    MeanCVaR,
)
from wager.smoothers import Smoother
from wager.types import (
    OutcomeFn,
    PrecomputedOutcomes,
    Sense,
    StudyData,
    StudySimulator,
)
from wager.voi import EVPIResult, EVPPIResult, EVSIResult, evpi, evppi, evsi

_RESULT_CONFIG = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)
_BOUNDARY_CONFIG = ConfigDict(arbitrary_types_allowed=True)


class Constraint(BaseModel):
    """Feasibility bound on a :class:`Criterion` in the decision's native framing.

    Bounds ``lower`` and ``upper`` are evaluated against the criterion score in
    the caller's native units (payoffs for ``sense="maximise"``, positive losses
    for ``sense="minimise"``). An action is feasible iff
    ``lower <= score <= upper``.
    """

    model_config = _RESULT_CONFIG

    criterion: Criterion
    lower: float | None = Field(default=None, allow_inf_nan=False)
    upper: float | None = Field(default=None, allow_inf_nan=False)

    def __init__(
        self,
        criterion: Criterion,
        *,
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        super().__init__(criterion=criterion, lower=lower, upper=upper)

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        if self.lower is None and self.upper is None:
            raise ValueError("Provide at least one of `lower` or `upper`.")
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
        ):
            raise ValueError(
                f"Constraint lower bound ({self.lower:g}) exceeds upper bound "
                f"({self.upper:g})."
            )
        return self

    @property
    def name(self) -> str:
        """Human-readable label describing the constraint bounds."""
        if self.lower is not None and self.upper is not None:
            return f"{self.lower:g} <= {self.criterion.name} <= {self.upper:g}"
        if self.lower is not None:
            return f"{self.criterion.name} >= {self.lower:g}"
        assert self.upper is not None
        return f"{self.criterion.name} <= {self.upper:g}"


class DecisionResult(BaseModel):
    """Result of solving a discrete decision problem under a single criterion."""

    model_config = _RESULT_CONFIG

    best_action: Any
    best_score: float = Field(allow_inf_nan=False)
    criterion: str
    sense: Sense
    table: xr.Dataset

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield build_decision_renderable(self)

    def __str__(self) -> str:
        return render_plain(build_decision_renderable(self))

    def _repr_html_(self) -> str:
        return format_decision_html(self)


class ComparisonResult(BaseModel):
    """Side-by-side comparison of candidate actions across multiple criteria."""

    model_config = _RESULT_CONFIG

    sense: Sense
    winners: dict[str, Any]
    table: xr.Dataset

    @property
    def unanimous(self) -> bool:
        return len(set(self.winners.values())) <= 1

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield build_comparison_renderable(self)

    def __str__(self) -> str:
        return render_plain(build_comparison_renderable(self))

    def _repr_html_(self) -> str:
        return format_comparison_html(self)


class Decision:
    """Discrete Bayesian decision problem backed by an ``xarray.DataArray``."""

    @validate_call(config=_BOUNDARY_CONFIG)
    def __init__(
        self,
        belief: Belief,
        actions: Sequence[Any],
        *,
        payoff: OutcomeFn | None = None,
        loss: OutcomeFn | None = None,
    ) -> None:
        if (payoff is None) == (loss is None):
            raise ValueError("Provide exactly one of `payoff` or `loss`.")
        resolved_actions = _validate_actions(actions)

        fn = payoff if payoff is not None else loss
        assert fn is not None
        sense: Sense = "maximise" if payoff is not None else "minimise"
        sign = 1.0 if sense == "maximise" else -1.0

        sample_dims = belief.sample_dims
        sample_shape = tuple(belief.dataset.sizes[d] for d in sample_dims)
        sample_coords = {
            d: belief.dataset.coords[d]
            for d in sample_dims
            if d in belief.dataset.coords
        }

        slices: list[np.ndarray] = []
        for action in resolved_actions:
            raw = fn(action, belief.dataset)
            arr = _coerce_outcome(raw, sample_dims, sample_shape, action)
            require_finite(arr, f"Outcome for action {action!r}")
            slices.append(sign * arr)

        stacked = np.stack(slices, axis=-1)
        coords: dict[str, Any] = {
            **sample_coords,
            C.ACTION_DIM: _action_coord(resolved_actions),
        }
        self._belief: Belief | None = belief
        self._actions: tuple[Any, ...] = resolved_actions
        self._sense: Sense = sense
        self._sample_dims: tuple[str, ...] = sample_dims
        self._payoffs: xr.DataArray = xr.DataArray(
            stacked, dims=(*sample_dims, C.ACTION_DIM), coords=coords
        )

    @classmethod
    @validate_call(config=_BOUNDARY_CONFIG)
    def from_payoffs(
        cls,
        payoffs: PrecomputedOutcomes,
        *,
        belief: Belief | None = None,
    ) -> Self:
        """Construct a Decision from precomputed payoffs (higher is better)."""
        da, sample_dims, actions = _normalise_precomputed(payoffs)
        return cls._from_array(
            da, sample_dims, actions, sense="maximise", belief=belief
        )

    @classmethod
    @validate_call(config=_BOUNDARY_CONFIG)
    def from_losses(
        cls,
        losses: PrecomputedOutcomes,
        *,
        belief: Belief | None = None,
    ) -> Self:
        """Construct a Decision from precomputed losses (lower is better)."""
        da, sample_dims, actions = _normalise_precomputed(losses)
        return cls._from_array(
            da, sample_dims, actions, sense="minimise", belief=belief
        )

    @classmethod
    def from_dataframe(
        cls,
        frame: IntoDataFrame,
        *,
        sense: Sense = "maximise",
        belief: Belief | None = None,
    ) -> Self:
        """Construct a Decision from a Narwhals-supported DataFrame of outcomes."""
        nw_frame = nw.from_native(frame, eager_only=True)
        da, sample_dims, actions = _normalise_mapping(
            {col: nw_frame[col].to_numpy() for col in nw_frame.columns}
        )
        return cls._from_array(da, sample_dims, actions, sense=sense, belief=belief)

    @classmethod
    @validate_call(config=_BOUNDARY_CONFIG)
    def _from_array(
        cls,
        da: xr.DataArray,
        sample_dims: tuple[str, ...],
        actions: tuple[Any, ...],
        *,
        sense: Sense,
        belief: Belief | None,
    ) -> Self:
        require_finite(np.asarray(da.values, dtype=np.float64), "outcomes")
        if belief is not None and belief.n_samples != int(
            np.prod([da.sizes[d] for d in sample_dims])
        ):
            raise ValueError("Precomputed outcomes sample count does not match belief.")

        sign = 1.0 if sense == "maximise" else -1.0
        instance = cls.__new__(cls)
        instance._belief = belief
        instance._actions = actions
        instance._sense = sense
        instance._sample_dims = sample_dims
        instance._payoffs = (sign * da).astype(np.float64)
        return instance

    @property
    def belief(self) -> Belief | None:
        return self._belief

    @property
    def actions(self) -> tuple[Any, ...]:
        return self._actions

    @property
    def sense(self) -> Sense:
        return self._sense

    @property
    def sample_dims(self) -> tuple[str, ...]:
        return self._sample_dims

    @property
    def n_samples(self) -> int:
        return int(np.prod([self._payoffs.sizes[d] for d in self._sample_dims]))

    @property
    def n_chains(self) -> int | None:
        return (
            int(self._payoffs.sizes[C.CHAIN_DIM])
            if self._sample_dims == C.MCMC_DIMS
            else None
        )

    @property
    def payoffs(self) -> xr.DataArray:
        """Canonical higher-is-better payoffs with dims ``(*sample_dims, 'action')``."""
        return self._payoffs.copy()

    @property
    def outcomes(self) -> xr.DataArray:
        """Outcomes in caller's native sign (payoffs or positive losses)."""
        sign = 1.0 if self._sense == "maximise" else -1.0
        return (sign * self._payoffs).copy()

    @validate_call(config=_BOUNDARY_CONFIG)
    def solve(
        self,
        criterion: Criterion | None = None,
        *,
        constraints: Sequence[Constraint] = (),
    ) -> DecisionResult:
        """Evaluate all actions under ``criterion`` (defaults to ExpectedValue)."""
        active: Criterion = ExpectedValue() if criterion is None else criterion
        stacked = stack_samples(self._payoffs, self._sample_dims)
        eval_crit, canon_vals, display_scores = _evaluate_criterion(
            active, stacked, self._sense
        )
        feasible = (
            _evaluate_constraints(constraints, stacked, self._sense, len(self._actions))
            if constraints
            else None
        )

        data = np.asarray(
            stacked.transpose(C.SAMPLE_DIM, C.ACTION_DIM).values, dtype=np.float64
        )
        best_per_draw = np.max(data, axis=1, keepdims=True)
        expected_regret = np.mean(best_per_draw - data, axis=0)
        is_best = data == best_per_draw
        prob_best = np.mean(is_best / np.sum(is_best, axis=1, keepdims=True), axis=0)

        sign = 1.0 if self._sense == "maximise" else -1.0
        expected_native = sign * np.mean(data, axis=0)

        if feasible is not None:
            feasible_indices = np.flatnonzero(feasible)
            best_idx = int(
                feasible_indices[int(np.argmax(canon_vals[feasible_indices]))]
            )
        else:
            best_idx = int(np.argmax(canon_vals))

        mc_se, diff_se, ess = criterion_uncertainty(
            eval_crit, self._payoffs, self._sample_dims, best_idx
        )
        diff = display_scores - display_scores[best_idx]
        action_coord = self._payoffs.coords[C.ACTION_DIM]
        data_vars: dict[str, Any] = {
            "score": ((C.ACTION_DIM,), display_scores),
            "mc_se": ((C.ACTION_DIM,), mc_se),
            "diff": ((C.ACTION_DIM,), diff),
            "diff_se": ((C.ACTION_DIM,), diff_se),
            "expected": ((C.ACTION_DIM,), expected_native),
            "expected_regret": ((C.ACTION_DIM,), expected_regret),
            "prob_best": ((C.ACTION_DIM,), prob_best),
            "ess": ((C.ACTION_DIM,), ess),
        }
        if feasible is not None:
            data_vars["feasible"] = ((C.ACTION_DIM,), feasible)
        table = xr.Dataset(data_vars, coords={C.ACTION_DIM: action_coord})
        return DecisionResult(
            best_action=self._actions[best_idx],
            best_score=float(display_scores[best_idx]),
            criterion=active.name,
            sense=self._sense,
            table=table,
        )

    @validate_call(config=_BOUNDARY_CONFIG)
    def compare(
        self,
        criteria: Sequence[Criterion] | Mapping[str, Criterion] | None = None,
        *,
        constraints: Sequence[Constraint] = (),
    ) -> ComparisonResult:
        """Compare candidate actions side-by-side across multiple criteria."""
        named = _resolve_criteria_map(criteria)
        if not named:
            raise ValueError("Provide at least one criterion to compare.")

        results = {
            label: self.solve(crit, constraints=constraints)
            for label, crit in named.items()
        }
        winners = {label: res.best_action for label, res in results.items()}
        labels = list(results.keys())
        table = xr.concat(
            [results[label].table for label in labels],
            dim=xr.DataArray(labels, dims=(C.CRITERION_DIM,), name=C.CRITERION_DIM),
        )
        return ComparisonResult(sense=self._sense, winners=winners, table=table)

    @validate_call(config=_BOUNDARY_CONFIG)
    def evpi(self, criterion: Criterion | None = None) -> EVPIResult:
        """Compute Value of Perfect Information under a cash-invariant criterion."""
        return evpi(
            self._payoffs,
            sample_dims=self._sample_dims,
            sense=self._sense,
            criterion=criterion,
        )

    @validate_call(config=_BOUNDARY_CONFIG)
    def evppi(
        self,
        params: str | Sequence[str],
        *,
        smoother: Smoother | None = None,
        n_folds: int = C.DEFAULT_CV_FOLDS,
    ) -> EVPPIResult:
        """Compute Expected Value of Partial Perfect Information for ``params``.

        Estimates the expected gain from resolving uncertainty in the specified
        subset of belief parameters before choosing an action, using
        chain-aware cross-fitted conditional-expectation regression under
        :class:`ExpectedValue`.

        Args:
            params: Single parameter name or sequence of parameter names in
                ``self.belief``. Trailing non-sample dimensions on selected
                variables are flattened into predictor columns.
            smoother: Conditional-expectation estimator implementing
                :class:`Smoother`. Defaults to :class:`PenalisedSpline`.
            n_folds: Number of contiguous folds used on flat or single-chain
                draws (multi-chain MCMC draws always split by chain).

        Returns:
            An :class:`EVPPIResult` containing the unclamped cross-fitted
            estimate, paired Monte Carlo standard error, effective sample size,
            and per-action out-of-fold ``R²`` fit diagnostics.

        Raises:
            ValueError: If this decision has no attached :class:`Belief`, if
                ``params`` is empty or duplicated, or if draws are invalid.
            KeyError: If any parameter in ``params`` is not in ``self.belief``.
        """
        if self._belief is None:
            raise ValueError(
                "Decision.evppi() requires a Belief. Construct Decision with a "
                "Belief or pass `belief=...` to `from_payoffs`, `from_losses`, or "
                "`from_dataframe`."
            )
        return evppi(
            self._payoffs,
            self._belief,
            params,
            sample_dims=self._sample_dims,
            sense=self._sense,
            smoother=smoother,
            n_folds=n_folds,
        )

    @validate_call(config=_BOUNDARY_CONFIG)
    def evsi(
        self,
        *,
        data: StudyData | None = None,
        simulate: StudySimulator | None = None,
        seed: int | np.random.Generator | None = None,
        cost: float | None = None,
        smoother: Smoother | None = None,
        n_folds: int = C.DEFAULT_CV_FOLDS,
    ) -> EVSIResult:
        """Compute Expected Value of Sample Information (and optional ENBS).

        Estimates the expected gain from observing finite, noisy data from a
        proposed study before acting, using chain-aware cross-fitted
        conditional-expectation regression under :class:`ExpectedValue`.
        Provide either pre-simulated study summaries via ``data`` or a
        simulator callable via ``simulate``.

        Args:
            data: Pre-simulated study summary statistics aligned with
                ``self.sample_dims`` (``xarray.DataArray``, ``xarray.Dataset``,
                or ``numpy.ndarray``). Mutually exclusive with ``simulate``.
            simulate: Callable ``(dataset, rng) -> StudyData`` generating
                synthetic study summaries per posterior draw from
                ``self.belief.dataset``. Mutually exclusive with ``data``.
            seed: Optional integer seed or :class:`numpy.random.Generator` used
                with ``simulate``. Not permitted with ``data``.
            cost: Optional non-negative study cost in the decision's native
                outcome units. When given, reports Expected Net Benefit of
                Sampling (``net_benefit = value - cost``).
            smoother: Conditional-expectation estimator implementing
                :class:`Smoother`. Defaults to :class:`PenalisedSpline`.
            n_folds: Number of contiguous folds used on flat or single-chain
                draws (multi-chain MCMC draws always split by chain).

        Returns:
            An :class:`EVSIResult` containing the unclamped cross-fitted EVSI
            estimate, optional ``net_benefit`` (ENBS), paired Monte Carlo
            standard error, effective sample size, and per-action out-of-fold
            ``R²`` diagnostics.

        Raises:
            ValueError: If neither or both of ``data`` and ``simulate`` are
                given, if ``seed`` is passed with ``data``, if ``simulate`` is
                used without an attached :class:`Belief`, if ``cost`` is
                negative or non-finite, or if study summaries are invalid.
            TypeError: If ``smoother`` does not implement :class:`Smoother`.
        """
        return evsi(
            self._payoffs,
            sample_dims=self._sample_dims,
            data=data,
            simulate=simulate,
            belief=self._belief,
            seed=seed,
            cost=cost,
            sense=self._sense,
            smoother=smoother,
            n_folds=n_folds,
        )


def _identity_scores(scores: xr.DataArray) -> xr.DataArray:
    return scores


def _negate_scores(scores: xr.DataArray) -> xr.DataArray:
    return -scores


def _adapt_for_sense(
    criterion: Criterion, sense: Sense
) -> tuple[Criterion, Callable[[xr.DataArray], xr.DataArray]]:
    if sense == "maximise":
        return criterion, _identity_scores
    if isinstance(criterion, LossFramedCriterion):
        return criterion.canonical_for_loss(), criterion.to_loss_score
    return criterion, _negate_scores


def _evaluate_criterion(
    criterion: Criterion,
    stacked_payoffs: xr.DataArray,
    sense: Sense,
) -> tuple[Criterion, np.ndarray, np.ndarray]:
    eval_crit, to_native = _adapt_for_sense(criterion, sense)
    canonical_scores = eval_crit.score(stacked_payoffs)
    if canonical_scores.dims != (C.ACTION_DIM,):
        raise ValueError(
            f"Criterion {criterion.name!r} returned dims {canonical_scores.dims!r}, "
            f"expected ({C.ACTION_DIM!r},)."
        )
    canon_vals = np.asarray(canonical_scores.values, dtype=np.float64)
    require_finite(canon_vals, f"Scores from {criterion.name!r}")
    native_vals = np.asarray(to_native(canonical_scores).values, dtype=np.float64)
    require_finite(native_vals, f"Scores from {criterion.name!r}")
    return eval_crit, canon_vals, native_vals


def _evaluate_constraints(
    constraints: Sequence[Constraint],
    stacked_payoffs: xr.DataArray,
    sense: Sense,
    n_actions: int,
) -> np.ndarray:
    feasible = np.ones(n_actions, dtype=bool)
    violated: list[str] = []
    for constraint in constraints:
        _, _, native_vals = _evaluate_criterion(
            constraint.criterion, stacked_payoffs, sense
        )
        mask = np.ones(n_actions, dtype=bool)
        if constraint.lower is not None:
            mask &= native_vals >= constraint.lower
        if constraint.upper is not None:
            mask &= native_vals <= constraint.upper
        if not np.all(mask):
            violated.append(constraint.name)
        feasible &= mask
    if not np.any(feasible):
        details = ", ".join(violated)
        raise ValueError(
            f"No feasible action satisfies all constraints; violated: {details}."
        )
    return feasible


def _resolve_criteria_map(
    criteria: Sequence[Criterion] | Mapping[str, Criterion] | None,
) -> dict[str, Criterion]:
    if criteria is None:
        defaults: tuple[Criterion, ...] = (
            ExpectedValue(),
            MeanCVaR(alpha=C.DEFAULT_CVAR_ALPHA, risk_weight=C.DEFAULT_RISK_WEIGHT),
            CVaR(alpha=C.DEFAULT_CVAR_ALPHA),
        )
        return {c.name: c for c in defaults}
    if isinstance(criteria, Mapping):
        return dict(criteria)
    named: dict[str, Criterion] = {}
    for c in criteria:
        if c.name in named:
            raise ValueError(
                f"Duplicate criterion name {c.name!r}; pass a dict of labels."
            )
        named[c.name] = c
    return named


def _validate_actions(actions: Sequence[Any]) -> tuple[Any, ...]:
    resolved = tuple(actions)
    if not resolved:
        raise ValueError("Provide at least one candidate action.")
    seen: set[Any] = set()
    for action in resolved:
        try:
            if action in seen:
                raise ValueError(f"Duplicate action {action!r}.")
            seen.add(action)
        except TypeError as exc:
            raise TypeError(f"Actions must be hashable; got {action!r}.") from exc
    return resolved


def _action_coord(actions: tuple[Any, ...]) -> np.ndarray:
    arr = np.empty(len(actions), dtype=object)
    arr[:] = actions
    if all(isinstance(a, (int, float, str, np.generic)) for a in actions):
        typed = np.asarray(actions)
        if typed.ndim == 1:
            return typed
    return arr


def _coerce_outcome(
    raw: Any,
    sample_dims: tuple[str, ...],
    sample_shape: tuple[int, ...],
    action: Any,
) -> np.ndarray:
    if isinstance(raw, xr.DataArray):
        if raw.ndim == 0:
            return np.full(sample_shape, float(raw.values), dtype=np.float64)
        extra = [d for d in raw.dims if d not in sample_dims]
        if extra:
            raise ValueError(
                f"Outcome for action {action!r} still has unreduced dim(s) {extra!r}; "
                "reduce them with e.g. `.sum(...)` or `.sel(...)`."
            )
        if set(raw.dims) != set(sample_dims):
            raise ValueError(
                f"Outcome for action {action!r} has dims {raw.dims!r}, "
                f"expected {sample_dims!r}."
            )
        return np.asarray(raw.transpose(*sample_dims).values, dtype=np.float64)

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(sample_shape, float(arr), dtype=np.float64)
    if arr.shape != sample_shape:
        raise ValueError(
            f"Outcome for action {action!r} returned shape {arr.shape}, "
            f"expected {sample_shape}."
        )
    return arr


def _normalise_precomputed(
    outcomes: PrecomputedOutcomes,
) -> tuple[xr.DataArray, tuple[str, ...], tuple[Any, ...]]:
    if isinstance(outcomes, xr.DataArray):
        return _normalise_dataarray(outcomes)
    return _normalise_mapping(outcomes)


def _normalise_dataarray(
    outcomes: xr.DataArray,
) -> tuple[xr.DataArray, tuple[str, ...], tuple[Any, ...]]:
    raw_dims = detect_sample_dims(tuple(outcomes.dims))
    da = outcomes
    if raw_dims == (C.DRAW_DIM,):
        da = da.rename({C.DRAW_DIM: C.SAMPLE_DIM})
        sample_dims: tuple[str, ...] = (C.SAMPLE_DIM,)
    else:
        sample_dims = raw_dims
    other = [d for d in da.dims if d not in sample_dims]
    if len(other) != 1:
        raise ValueError(
            f"Expected exactly one action dim alongside {sample_dims!r}; got {other!r}."
        )
    act_d = other[0]
    if act_d != C.ACTION_DIM:
        da = da.rename({act_d: C.ACTION_DIM})
    da = da.transpose(*sample_dims, C.ACTION_DIM)
    raw_actions = (
        list(da.coords[C.ACTION_DIM].values)
        if C.ACTION_DIM in da.coords
        else list(range(da.sizes[C.ACTION_DIM]))
    )
    actions = _validate_actions(raw_actions)
    return (
        da.assign_coords({C.ACTION_DIM: _action_coord(actions)}),
        sample_dims,
        actions,
    )


def _normalise_mapping(
    outcomes: Mapping[Any, Any],
) -> tuple[xr.DataArray, tuple[str, ...], tuple[Any, ...]]:
    actions = _validate_actions(list(outcomes.keys()))
    if any(isinstance(outcomes[a], xr.DataArray) for a in actions):
        raise TypeError(
            "Pass an xarray.DataArray with an action dimension "
            "(e.g. `xr.concat(..., dim='action')` or `ds.to_dataarray(dim='action')`), "
            "not a Dataset or mapping of DataArrays."
        )
    cols = [np.asarray(outcomes[a], dtype=np.float64) for a in actions]
    shape = cols[0].shape
    if len(shape) not in (1, 2) or any(c.shape != shape for c in cols):
        raise ValueError(
            "Precomputed arrays must share the same 1D (sample,) or "
            "2D (chain, draw) shape."
        )
    sample_dims = C.MCMC_DIMS if len(shape) == 2 else (C.SAMPLE_DIM,)
    da = xr.DataArray(
        np.stack(cols, axis=-1),
        dims=(*sample_dims, C.ACTION_DIM),
        coords={C.ACTION_DIM: _action_coord(actions)},
    )
    return da, sample_dims, actions
