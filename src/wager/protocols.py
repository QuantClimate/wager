"""Core protocols for Bayesian decision problems."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@runtime_checkable
class Belief(Protocol):
    """Posterior belief over uncertain states of the world.

    Any object exposing a fixed number of posterior draws as a mapping from
    variable names to arrays whose leading axis has length ``n_draws``
    satisfies this protocol.
    """

    @property
    def n_draws(self) -> int:
        """Number of posterior draws."""
        ...

    @property
    def variables(self) -> tuple[str, ...]:
        """Names of the uncertain variables represented by this belief."""
        ...

    def as_dict(self) -> Mapping[str, FloatArray]:
        """Return posterior draws as ``{name: array}`` with leading axis ``n_draws``."""
        ...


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
        """Score each candidate action given posterior payoff draws.

        Parameters
        ----------
        payoffs:
            Array of shape ``(n_draws, n_actions)`` containing realized payoffs
            for each draw and candidate action.

        Returns
        -------
        FloatArray
            Array of shape ``(n_actions,)`` containing the score for each action.
        """
        ...
