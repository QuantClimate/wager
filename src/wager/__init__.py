"""wager: Framework-agnostic Bayesian decision analysis and Value of Information."""

from wager.beliefs import Belief
from wager.criteria import (
    CARA,
    Criterion,
    CVaR,
    DifferentiableCriterion,
    ExpectedValue,
    MeanCVaR,
    from_callable,
)
from wager.decision import ComparisonResult, Decision, DecisionResult
from wager.voi import EVPIResult

__all__ = [
    "CARA",
    "Belief",
    "CVaR",
    "ComparisonResult",
    "Criterion",
    "Decision",
    "DecisionResult",
    "DifferentiableCriterion",
    "EVPIResult",
    "ExpectedValue",
    "MeanCVaR",
    "from_callable",
]
__version__ = "0.0.1"
