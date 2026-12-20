"""Unit tests for wager protocols, criteria, decisions, and EVPI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import wager
from wager import (
    ArrayBelief,
    Belief,
    Criterion,
    CVaR,
    Decision,
    ExpectedValue,
    as_belief,
)


@dataclass
class _FakeDataArray:
    values: np.ndarray
    dims: tuple[str, ...]


@dataclass
class _FakeDataset:
    data_vars: dict[str, _FakeDataArray]


@dataclass
class _FakeInferenceData:
    posterior: _FakeDataset


class _FakeDataFrame:
    def __init__(self, data: dict[str, np.ndarray]) -> None:
        self._data = data
        self.columns = list(data.keys())

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[key]


def test_protocol_conformance() -> None:
    belief = ArrayBelief({"x": np.array([1.0, 2.0, 3.0])})
    assert isinstance(belief, Belief)
    assert isinstance(ExpectedValue(), Criterion)
    assert isinstance(CVaR(0.05), Criterion)


def test_as_belief_adapters() -> None:
    # Dict
    b_dict = as_belief({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    assert b_dict.n_draws == 3
    assert b_dict.variables == ("a", "b")

    # Duck-typed ArviZ InferenceData with (chain, draw) axes
    idata = _FakeInferenceData(
        posterior=_FakeDataset(
            data_vars={
                "theta": _FakeDataArray(
                    values=np.arange(12.0).reshape(2, 6),
                    dims=("chain", "draw"),
                ),
            }
        )
    )
    b_arviz = as_belief(idata)
    assert b_arviz.n_draws == 12
    assert b_arviz.as_dict()["theta"].shape == (12,)

    # Duck-typed DataFrame
    df = _FakeDataFrame({"x": np.array([10.0, 20.0])})
    b_df = as_belief(df)
    assert b_df.n_draws == 2
    assert np.allclose(b_df.as_dict()["x"], [10.0, 20.0])


def test_expected_value_and_cvar_shift_decision() -> None:
    # Safe action always pays 5.0; risky action pays 10.0 90% of the time and -30.0 10%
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
    np.testing.assert_allclose(
        CVaR(alpha=1.0).score(payoffs),
        ExpectedValue().score(payoffs),
    )


def test_loss_mode_minimizes_expected_loss() -> None:
    belief = {"y": np.array([0.0, 2.0, 4.0])}  # mean is 2.0
    problem = Decision(
        belief=belief,
        actions=[0.0, 2.0, 4.0],
        loss=lambda a, d: (d["y"] - a) ** 2,
    )
    res = problem.solve()
    assert res.best_action == 2.0
    # E[(y - 2)^2] = (4 + 0 + 4) / 3, negated as payoff
    assert np.isclose(res.best_score, -8.0 / 3.0)


def test_evpi_analytical() -> None:
    # 50/50 coin flip: action A pays (10, 0), action B pays (0, 10).
    # Without info: max expected payoff = 5. With perfect info: always get 10.
    # Therefore EVPI = 5.0 exactly.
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

        def score(self, payoffs: np.ndarray) -> np.ndarray:
            return np.min(payoffs, axis=0)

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
