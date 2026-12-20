"""Discrete Bayesian decision problems and Value of Information."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr

from wager.beliefs import Belief, as_belief
from wager.config import Constants as C
from wager.criteria import Criterion, ExpectedValue
from wager.types import FloatArray

PayoffFn = Callable[[Any, Any], Any]


@dataclass(frozen=True)
class DecisionResult:
    """Result of solving a discrete decision problem under a criterion."""

    criterion: str
    actions: tuple[Any, ...]
    scores: FloatArray
    expected_payoffs: FloatArray
    expected_regrets: FloatArray
    prob_best: FloatArray
    best_index: int

    @property
    def best_action(self) -> Any:
        return self.actions[self.best_index]

    @property
    def best_score(self) -> float:
        return float(self.scores[self.best_index])


@dataclass(frozen=True)
class EVPIResult:
    """Expected Value of Perfect Information estimate with Monte Carlo SE."""

    value: float
    mc_se: float
    expected_value_with_perfect_info: float
    expected_value_current: float


class Decision:
    """A discrete decision problem over posterior draws.

    Use either ``Decision(belief=..., actions=..., payoff=...)`` (or ``loss=...``)
    or ``Decision.from_payoffs({...})`` when payoffs per option are already
    computed.
    """

    def __init__(
        self,
        *,
        belief: Any,
        actions: Sequence[Any],
        payoff: PayoffFn | None = None,
        loss: PayoffFn | None = None,
    ) -> None:
        if (payoff is None) == (loss is None):
            raise ValueError("Provide exactly one of `payoff` or `loss`.")
        if not actions:
            raise ValueError("Provide at least one candidate action.")

        resolved_belief: Belief = as_belief(belief)
        draws = resolved_belief.stacked()
        fn = payoff if payoff is not None else loss
        assert fn is not None
        sign = 1.0 if payoff is not None else -1.0

        columns: list[FloatArray] = []
        for action in actions:
            col = np.asarray(fn(action, draws), dtype=np.float64)
            if col.shape != (resolved_belief.n_samples,):
                raise ValueError(
                    f"Payoff/loss for action {action!r} returned shape {col.shape}, "
                    f"expected ({resolved_belief.n_samples},)."
                )
            columns.append(sign * col)

        self._belief: Belief | None = resolved_belief
        self._actions: tuple[Any, ...] = tuple(actions)
        self._payoffs: FloatArray = np.column_stack(columns)

    @classmethod
    def from_payoffs(
        cls,
        payoffs: Mapping[Any, Any],
    ) -> Decision:
        """Construct a Decision directly from precomputed payoffs per action."""
        if not payoffs:
            raise ValueError("Provide payoffs for at least one action.")

        actions = tuple(payoffs.keys())
        columns: list[FloatArray] = []
        n_draws: int | None = None
        for action, values in payoffs.items():
            col = np.asarray(values, dtype=np.float64)
            if col.ndim != 1 or col.shape[0] == 0:
                raise ValueError(
                    f"Payoffs for action {action!r} must be a non-empty 1D array."
                )
            if n_draws is None:
                n_draws = int(col.shape[0])
            elif col.shape[0] != n_draws:
                raise ValueError(
                    f"Action {action!r} has {col.shape[0]} draws, expected {n_draws}."
                )
            columns.append(col)

        instance = cls.__new__(cls)
        instance._belief = None
        instance._actions = actions
        instance._payoffs = np.column_stack(columns)
        return instance

    @property
    def belief(self) -> Belief | None:
        return self._belief

    @property
    def actions(self) -> tuple[Any, ...]:
        return self._actions

    @property
    def payoffs(self) -> FloatArray:
        return self._payoffs.copy()

    @property
    def n_draws(self) -> int:
        return int(self._payoffs.shape[0])

    def solve(self, criterion: Criterion | None = None) -> DecisionResult:
        """Evaluate all actions under ``criterion`` (defaults to ExpectedValue)."""
        active: Criterion = ExpectedValue() if criterion is None else criterion
        if not isinstance(active, Criterion):
            raise TypeError(
                f"Expected a Criterion, got {type(active).__name__!r}. "
                "Wrap callables with `wager.from_callable(...)`."
            )
        payoffs_da = xr.DataArray(
            self._payoffs,
            dims=(C.SAMPLE_DIM, "action"),
            coords={"action": np.asarray(self._actions, dtype=object)},
        )
        scores_da = active.score(payoffs_da)
        scores = np.asarray(scores_da.values, dtype=np.float64)
        if scores.shape != (len(self._actions),):
            raise ValueError(
                f"Criterion {active.name!r} returned shape {scores.shape}, "
                f"expected ({len(self._actions)},)."
            )

        expected_payoffs = np.mean(self._payoffs, axis=0)
        best_per_draw = np.max(self._payoffs, axis=1, keepdims=True)
        regrets = best_per_draw - self._payoffs
        expected_regrets = np.mean(regrets, axis=0)

        # Share tie credit evenly across actions achieving the draw-wise maximum
        is_best = self._payoffs == best_per_draw
        prob_best = np.mean(is_best / np.sum(is_best, axis=1, keepdims=True), axis=0)

        best_index = int(np.argmax(scores))
        return DecisionResult(
            criterion=active.name,
            actions=self._actions,
            scores=scores,
            expected_payoffs=expected_payoffs,
            expected_regrets=expected_regrets,
            prob_best=prob_best,
            best_index=best_index,
        )

    def evpi(self) -> EVPIResult:
        """Compute the Expected Value of Perfect Information (EVPI)."""
        best_per_draw = np.max(self._payoffs, axis=1)
        expected_payoffs = np.mean(self._payoffs, axis=0)
        best_action_idx = int(np.argmax(expected_payoffs))
        current_payoffs = self._payoffs[:, best_action_idx]

        # Draw-wise opportunity loss of acting under current uncertainty
        regret_of_best = best_per_draw - current_payoffs
        evpi_value = float(np.mean(regret_of_best))
        mc_se = (
            float(np.std(regret_of_best, ddof=1) / np.sqrt(self.n_draws))
            if self.n_draws > 1
            else 0.0
        )
        return EVPIResult(
            value=evpi_value,
            mc_se=mc_se,
            expected_value_with_perfect_info=float(np.mean(best_per_draw)),
            expected_value_current=float(expected_payoffs[best_action_idx]),
        )
