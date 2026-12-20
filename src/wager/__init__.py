"""wager: Framework-agnostic Bayesian decision analysis and Value of Information."""

from wager.beliefs import Belief, as_belief
from wager.criteria import CVaR, ExpectedValue
from wager.decision import Decision, DecisionResult, EVPIResult
from wager.protocols import Criterion

__all__ = [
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
