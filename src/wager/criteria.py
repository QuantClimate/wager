"""Decision criteria implementing the Criterion protocol."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wager.protocols import FloatArray


def _validate_payoffs(payoffs: FloatArray) -> FloatArray:
    arr = np.asarray(payoffs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            "payoffs must be a non-empty 2D array of shape (n_draws, n_actions)."
        )
    return arr


@dataclass(frozen=True)
class ExpectedValue:
    """Risk-neutral expected payoff criterion."""

    @property
    def name(self) -> str:
        return "expected_value"

    def score(self, payoffs: FloatArray) -> FloatArray:
        arr = _validate_payoffs(payoffs)
        return np.mean(arr, axis=0)


@dataclass(frozen=True)
class CVaR:
    """Conditional Value-at-Risk (Expected Shortfall) on the lower payoff tail.

    Parameters
    ----------
    alpha:
        Lower tail probability in ``(0, 1]``. For example, ``alpha=0.05``
        scores each action by the mean of its worst 5% of posterior payoffs.
    """

    alpha: float = 0.05

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}.")

    @property
    def name(self) -> str:
        return f"cvar_{self.alpha:g}"

    def score(self, payoffs: FloatArray) -> FloatArray:
        arr = _validate_payoffs(payoffs)
        n_draws = arr.shape[0]
        sorted_payoffs = np.sort(arr, axis=0)
        # Exact continuous Rockafellar-Uryasev empirical CVaR over uniform draws
        cutoff = self.alpha * n_draws
        full = int(np.floor(cutoff))
        remainder = cutoff - full
        total = np.sum(sorted_payoffs[:full], axis=0)
        if remainder > 0.0 and full < n_draws:
            total = total + remainder * sorted_payoffs[full]
        return total / cutoff
