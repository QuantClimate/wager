"""wager: Framework-agnostic Bayesian decision analysis and Value of Information."""

from wager.beliefs import ArrayBelief, as_belief
from wager.criteria import CVaR, ExpectedValue
from wager.decision import Decision, DecisionResult, EVPIResult
from wager.protocols import Belief, Criterion

__all__ = [
    "ArrayBelief",
    "Belief",
    "CVaR",
    "Criterion",
    "Decision",
    "DecisionResult",
    "EVPIResult",
    "ExpectedValue",
    "as_belief",
]
__version__ = "0.0.1"
