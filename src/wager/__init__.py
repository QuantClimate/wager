"""wager: Framework-agnostic Bayesian decision analysis and Value of Information."""

from wager.beliefs import Belief, as_belief
from wager.criteria import (
    CARA,
    Criterion,
    CVaR,
    ExpectedValue,
    MeanCVaR,
    from_callable,
)
from wager.decision import Decision, DecisionResult, EVPIResult

__all__ = [
    "CARA",
    "Belief",
    "CVaR",
    "Criterion",
    "Decision",
    "DecisionResult",
    "EVPIResult",
    "ExpectedValue",
    "MeanCVaR",
    "as_belief",
    "from_callable",
]
__version__ = "0.0.1"
