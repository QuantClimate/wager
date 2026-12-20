"""Discrete Bayesian decision composition with native payoff/loss framing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import singledispatch
from typing import Any

import narwhals as nw
import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field, validate_call

from wager._dims import detect_sample_dims, require_finite, stack_samples
from wager._uncertainty import criterion_uncertainty
from wager.beliefs import Belief, as_belief
from wager.config import Constants as C
from wager.criteria import Criterion, CVaR, ExpectedValue, MeanCVaR
from wager.types import OutcomeFn, Sense
from wager.voi import EVPIResult, evpi

_RESULT_CONFIG = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)


class DecisionResult(BaseModel):
    """Result of solving a discrete decision problem under a single criterion."""

    model_config = _RESULT_CONFIG

    best_action: Any
    best_score: float = Field(allow_inf_nan=False)
    criterion: str
    sense: Sense
    table: xr.Dataset

    def __str__(self) -> str:
        header = (
            f"DecisionResult(criterion={self.criterion!r}, sense={self.sense!r}, "
            f"best_action={self.best_action!r}, best_score={self.best_score:.4g})"
        )
        cols = list(self.table.data_vars)
        actions = list(self.table.coords[C.ACTION_DIM].values)
        lines = [header, f"  {C.ACTION_DIM}  " + "  ".join(f"{c:>14s}" for c in cols)]
        for idx, action in enumerate(actions):
            mark = "*" if action == self.best_action else " "
            vals = "  ".join(f"{float(self.table[c].values[idx]):14.4g}" for c in cols)
            lines.append(f"{mark} {str(action):<6s}  {vals}")
        return "\n".join(lines)


class ComparisonResult(BaseModel):
    """Side-by-side comparison of candidate actions across multiple criteria."""

    model_config = _RESULT_CONFIG

    sense: Sense
    winners: dict[str, Any]
    table: xr.Dataset

    @property
    def unanimous(self) -> bool:
        return len(set(self.winners.values())) <= 1

    def __str__(self) -> str:
        status = "unanimous" if self.unanimous else "diverges"
        lines = [f"ComparisonResult(sense={self.sense!r}, {status})"]
        for crit, winner in self.winners.items():
            score = float(
                self.table["score"].sel({C.CRITERION_DIM: crit, C.ACTION_DIM: winner})
            )
            lines.append(f"  {crit}: best={winner!r} (score={score:.4g})")
        return "\n".join(lines)


class Decision:
    """Discrete Bayesian decision problem backed by an ``xarray.DataArray``."""

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def __init__(
        self,
        belief: Any,
        actions: Sequence[Any],
        *,
        payoff: OutcomeFn | None = None,
        loss: OutcomeFn | None = None,
        group: str | None = None,
    ) -> None:
        if (payoff is None) == (loss is None):
            raise ValueError("Provide exactly one of `payoff` or `loss`.")
        resolved_actions = _validate_actions(actions)
        resolved_belief = as_belief(belief, group=group)

        fn = payoff if payoff is not None else loss
        assert fn is not None
        sense: Sense = "maximise" if payoff is not None else "minimise"
        sign = 1.0 if sense == "maximise" else -1.0

        sample_dims = resolved_belief.sample_dims
        sample_shape = tuple(resolved_belief.dataset.sizes[d] for d in sample_dims)
        sample_coords = {
            d: resolved_belief.dataset.coords[d]
            for d in sample_dims
            if d in resolved_belief.dataset.coords
        }

        slices: list[np.ndarray] = []
        for action in resolved_actions:
            raw = fn(action, resolved_belief.dataset)
            arr = _coerce_outcome(raw, sample_dims, sample_shape, action)
            require_finite(arr, f"Outcome for action {action!r}")
            slices.append(sign * arr)

        stacked = np.stack(slices, axis=-1)
        coords: dict[str, Any] = {
            **sample_coords,
            C.ACTION_DIM: _action_coord(resolved_actions),
        }
        self._belief: Belief | None = resolved_belief
        self._actions: tuple[Any, ...] = resolved_actions
        self._sense: Sense = sense
        self._sample_dims: tuple[str, ...] = sample_dims
        self._payoffs: xr.DataArray = xr.DataArray(
            stacked, dims=(*sample_dims, C.ACTION_DIM), coords=coords
        )

    @classmethod
    def from_payoffs(
        cls,
        payoffs: Any,
        *,
        belief: Any | None = None,
    ) -> Decision:
        """Construct a Decision from precomputed payoffs (higher is better)."""
        return cls._from_outcomes(payoffs, sense="maximise", belief=belief)

    @classmethod
    def from_losses(
        cls,
        losses: Any,
        *,
        belief: Any | None = None,
    ) -> Decision:
        """Construct a Decision from precomputed losses (lower is better)."""
        return cls._from_outcomes(losses, sense="minimise", belief=belief)

    @classmethod
    def _from_outcomes(
        cls,
        outcomes: Any,
        *,
        sense: Sense,
        belief: Any | None,
    ) -> Decision:
        da, sample_dims, actions = _normalise_precomputed(outcomes)
        require_finite(np.asarray(da.values, dtype=np.float64), "outcomes")
        resolved_belief = as_belief(belief) if belief is not None else None
        if resolved_belief is not None and resolved_belief.n_samples != int(
            np.prod([da.sizes[d] for d in sample_dims])
        ):
            raise ValueError("Precomputed outcomes sample count does not match belief.")

        sign = 1.0 if sense == "maximise" else -1.0
        instance = cls.__new__(cls)
        instance._belief = resolved_belief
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

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def solve(self, criterion: Criterion | None = None) -> DecisionResult:
        """Evaluate all actions under ``criterion`` (defaults to ExpectedValue)."""
        active: Criterion = ExpectedValue() if criterion is None else criterion
        stacked = stack_samples(self._payoffs, self._sample_dims)
        canonical_scores = active.score(stacked)
        if canonical_scores.dims != (C.ACTION_DIM,):
            raise ValueError(
                f"Criterion {active.name!r} returned dims {canonical_scores.dims!r}, "
                f"expected ({C.ACTION_DIM!r},)."
            )
        canon_vals = np.asarray(canonical_scores.values, dtype=np.float64)
        require_finite(canon_vals, f"Scores from {active.name!r}")

        data = np.asarray(
            stacked.transpose(C.SAMPLE_DIM, C.ACTION_DIM).values, dtype=np.float64
        )
        best_per_draw = np.max(data, axis=1, keepdims=True)
        expected_regret = np.mean(best_per_draw - data, axis=0)
        is_best = data == best_per_draw
        prob_best = np.mean(is_best / np.sum(is_best, axis=1, keepdims=True), axis=0)

        sign = 1.0 if self._sense == "maximise" else -1.0
        display_scores = sign * canon_vals
        expected_native = sign * np.mean(data, axis=0)

        best_idx = int(np.argmax(canon_vals))
        mc_se, diff_se, ess = criterion_uncertainty(
            active, self._payoffs, self._sample_dims, best_idx
        )
        diff = display_scores - display_scores[best_idx]
        action_coord = self._payoffs.coords[C.ACTION_DIM]
        table = xr.Dataset(
            {
                "score": ((C.ACTION_DIM,), display_scores),
                "mc_se": ((C.ACTION_DIM,), mc_se),
                "diff": ((C.ACTION_DIM,), diff),
                "diff_se": ((C.ACTION_DIM,), diff_se),
                "expected": ((C.ACTION_DIM,), expected_native),
                "expected_regret": ((C.ACTION_DIM,), expected_regret),
                "prob_best": ((C.ACTION_DIM,), prob_best),
                "ess": ((C.ACTION_DIM,), ess),
            },
            coords={C.ACTION_DIM: action_coord},
        )
        return DecisionResult(
            best_action=self._actions[best_idx],
            best_score=float(display_scores[best_idx]),
            criterion=active.name,
            sense=self._sense,
            table=table,
        )

    def compare(
        self,
        criteria: Sequence[Criterion] | Mapping[str, Criterion] | None = None,
    ) -> ComparisonResult:
        """Compare candidate actions side-by-side across multiple criteria."""
        named = _resolve_criteria_map(criteria)
        if not named:
            raise ValueError("Provide at least one criterion to compare.")

        results = {label: self.solve(crit) for label, crit in named.items()}
        winners = {label: res.best_action for label, res in results.items()}
        labels = list(results.keys())
        table = xr.concat(
            [results[label].table for label in labels],
            dim=xr.DataArray(labels, dims=(C.CRITERION_DIM,), name=C.CRITERION_DIM),
        )
        return ComparisonResult(sense=self._sense, winners=winners, table=table)

    def evpi(self) -> EVPIResult:
        """Compute Expected Value of Perfect Information."""
        return evpi(self._payoffs, sample_dims=self._sample_dims, sense=self._sense)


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


@singledispatch
def _coerce_outcome(
    raw: Any,
    sample_dims: tuple[str, ...],
    sample_shape: tuple[int, ...],
    action: Any,
) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(sample_shape, float(arr), dtype=np.float64)
    if arr.shape != sample_shape:
        raise ValueError(
            f"Outcome for action {action!r} returned shape {arr.shape}, "
            f"expected {sample_shape}."
        )
    return arr


@_coerce_outcome.register(xr.DataArray)
def _coerce_dataarray_outcome(
    raw: xr.DataArray,
    sample_dims: tuple[str, ...],
    sample_shape: tuple[int, ...],
    action: Any,
) -> np.ndarray:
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


@singledispatch
def _normalise_precomputed(
    outcomes: Any,
) -> tuple[xr.DataArray, tuple[str, ...], tuple[Any, ...]]:
    frame = nw.from_native(outcomes, eager_only=True)
    return _normalise_mapping({col: frame[col].to_numpy() for col in frame.columns})


@_normalise_precomputed.register(xr.DataArray)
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


@_normalise_precomputed.register(xr.Dataset)
def _normalise_dataset_outcomes(
    outcomes: xr.Dataset,
) -> tuple[xr.DataArray, tuple[str, ...], tuple[Any, ...]]:
    return _normalise_mapping(dict(outcomes.data_vars))


@_normalise_precomputed.register(Mapping)
def _normalise_mapping(
    outcomes: Mapping[Any, Any],
) -> tuple[xr.DataArray, tuple[str, ...], tuple[Any, ...]]:
    actions = _validate_actions(list(outcomes.keys()))
    return _normalise_mapping_values(outcomes[actions[0]], outcomes, actions)


@singledispatch
def _normalise_mapping_values(
    _first: Any,
    outcomes: Mapping[Any, Any],
    actions: tuple[Any, ...],
) -> tuple[xr.DataArray, tuple[str, ...], tuple[Any, ...]]:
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


@_normalise_mapping_values.register(xr.DataArray)
def _normalise_mapping_dataarrays(
    first: xr.DataArray,
    outcomes: Mapping[Any, Any],
    actions: tuple[Any, ...],
) -> tuple[xr.DataArray, tuple[str, ...], tuple[Any, ...]]:
    raw_dims = detect_sample_dims(tuple(first.dims))
    sample_dims = (C.SAMPLE_DIM,) if raw_dims == (C.DRAW_DIM,) else raw_dims
    arrays = []
    for a in actions:
        val = outcomes[a]
        if raw_dims == (C.DRAW_DIM,):
            val = val.rename({C.DRAW_DIM: C.SAMPLE_DIM})
        arrays.append(val.transpose(*sample_dims))
    da = xr.concat(arrays, dim=C.ACTION_DIM).assign_coords(
        {C.ACTION_DIM: _action_coord(actions)}
    )
    return da.transpose(*sample_dims, C.ACTION_DIM), sample_dims, actions
