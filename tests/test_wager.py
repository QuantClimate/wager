"""Unit tests for wager criteria, decisions, and EVPI."""

from __future__ import annotations

import numpy as np
import pytest

import wager
from wager import Criterion, CVaR, Decision, ExpectedValue, as_belief


def test_protocol_conformance() -> None:
    assert isinstance(ExpectedValue(), Criterion)
    assert isinstance(CVaR(alpha=0.05), Criterion)


def test_expected_value_and_cvar_shift_decision() -> None:
    safe = np.full(100, 5.0)
    risky = np.concatenate([np.full(10, -30.0), np.full(90, 10.0)])

    problem = Decision.from_payoffs({"safe": safe, "risky": risky})

    ev_res = problem.solve(ExpectedValue())
    assert ev_res.best_action == "risky"
    assert np.isclose(ev_res.best_score, 6.0)
    assert np.isclose(ev_res.prob_best[1], 0.9)

    cvar_res = problem.solve(CVaR(alpha=0.10))
    assert cvar_res.best_action == "safe"
    assert np.isclose(cvar_res.scores[0], 5.0)
    assert np.isclose(cvar_res.scores[1], -30.0)


def test_cvar_alpha_one_equals_expected_value() -> None:
    rng = np.random.default_rng(0)
    payoffs = rng.normal(size=(500, 3))
    problem = Decision.from_payoffs(
        {"a": payoffs[:, 0], "b": payoffs[:, 1], "c": payoffs[:, 2]}
    )
    np.testing.assert_allclose(
        problem.solve(CVaR(alpha=1.0)).scores,
        problem.solve(ExpectedValue()).scores,
    )


def test_loss_mode_minimizes_expected_loss() -> None:
    belief = {"y": np.array([0.0, 2.0, 4.0])}
    problem = Decision(
        belief=belief,
        actions=[0.0, 2.0, 4.0],
        loss=lambda a, d: (d["y"] - a) ** 2,
    )
    res = problem.solve()
    assert res.best_action == 2.0
    assert np.isclose(res.best_score, -8.0 / 3.0)


def test_evpi_analytical() -> None:
    problem = Decision.from_payoffs(
        {
            "A": np.array([10.0, 0.0, 10.0, 0.0]),
            "B": np.array([0.0, 10.0, 0.0, 10.0]),
        }
    )
    evpi = problem.evpi()
    assert np.isclose(evpi.expected_value_current, 5.0)
    assert np.isclose(evpi.expected_value_with_perfect_info, 10.0)
    assert np.isclose(evpi.value, 5.0)
    assert evpi.mc_se > 0.0


def test_custom_criterion_protocol() -> None:
    class WorstCase:
        name = "maximin"

        def score(self, payoffs):
            return payoffs.min(dim="sample")

    assert isinstance(WorstCase(), Criterion)
    problem = Decision.from_payoffs({"a": [1.0, 100.0], "b": [5.0, 6.0]})
    res = problem.solve(WorstCase())
    assert res.best_action == "b"
    assert np.isclose(res.best_score, 5.0)


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Decision(belief={"x": [1.0]}, actions=["a"])

    with pytest.raises(ValueError, match="alpha"):
        CVaR(alpha=0.0)

    with pytest.raises(TypeError, match="Unsupported belief"):
        as_belief(12345)


def test_version_exposed() -> None:
    assert wager.__version__ == "0.0.1"
