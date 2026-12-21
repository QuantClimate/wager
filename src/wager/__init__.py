"""wager: Framework-agnostic Bayesian decision analysis and Value of Information."""

from importlib.metadata import version

from wager.beliefs import Belief
from wager.criteria import (
    CARA,
    CashInvariantCriterion,
    Criterion,
    CVaR,
    DifferentiableCriterion,
    ExpectedValue,
    MeanCVaR,
    ThresholdProbability,
    from_callable,
)
from wager.decision import ComparisonResult, Constraint, Decision, DecisionResult
from wager.smoothers import PenalisedSpline, Smoother
from wager.voi import EVPIResult, EVPPIResult, EVSIResult

__all__ = [
    "CARA",
    "Belief",
    "CVaR",
    "CashInvariantCriterion",
    "ComparisonResult",
    "Constraint",
    "Criterion",
    "Decision",
    "DecisionResult",
    "DifferentiableCriterion",
    "EVPIResult",
    "EVPPIResult",
    "EVSIResult",
    "ExpectedValue",
    "MeanCVaR",
    "PenalisedSpline",
    "Smoother",
    "ThresholdProbability",
    "from_callable",
]
__version__ = version("wager")
