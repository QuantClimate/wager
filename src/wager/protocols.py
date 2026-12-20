"""Core protocol definitions."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@runtime_checkable
class Criterion(Protocol):
    """Rule that collapses posterior payoff draws into a scalar score per action.

    Higher scores are preferred; optimal actions maximize ``score(payoffs)``.
    """

    @property
    def name(self) -> str:
        """Human-readable identifier for the decision criterion."""
        ...

    def score(self, payoffs: FloatArray) -> FloatArray:
        """Score each candidate action given posterior payoff draws."""
        ...
