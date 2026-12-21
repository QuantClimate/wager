"""Tests for terminal (Rich) and notebook (HTML) result rendering."""

from __future__ import annotations

import io

import numpy as np
import xarray as xr
from qc_core import COLORS
from rich.console import Console

from wager import (
    Belief,
    Constraint,
    CVaR,
    Decision,
    EVPIResult,
    EVPPIResult,
    EVSIResult,
    ExpectedValue,
    MeanCVaR,
    from_callable,
)
from wager._display import _HTML_STYLE, _fmt_num, _fmt_se, _fmt_signed


def _rich_ansi(obj: object) -> str:
    buf = io.StringIO()
    console = Console(
        file=buf, force_terminal=True, color_system="truecolor", width=120
    )
    console.print(obj)
    return buf.getvalue()


def test_decision_result_expected_value_hides_expected_column() -> None:
    rng = np.random.default_rng(0)
    problem = Decision.from_payoffs(
        {
            "low": rng.normal(10.0, 1.0, size=600),
            "high": rng.normal(25.0, 1.0, size=600),
        }
    )
    res = problem.solve(ExpectedValue())

    text = str(res)
    assert "DecisionResult · expected_value · maximise · best: high" in text
    assert "expected" not in text.splitlines()[1]
    assert "* high" in text
    assert "—" in text
    assert "⚠" not in text

    html_out = res._repr_html_()
    assert "<table" in html_out
    assert "<th>expected</th>" not in html_out
    assert 'class="wager-best"' in html_out
    assert 'class="wager-warnings"' not in html_out

    ansi = _rich_ansi(res)
    assert "\x1b[" in ansi
    assert "high" in ansi


def test_decision_result_non_ev_loss_shows_expected_column() -> None:
    rng = np.random.default_rng(1)
    problem = Decision.from_losses(
        {
            "risky": rng.normal(10.0, 5.0, size=600),
            "safe": np.full(600, 12.0),
        }
    )
    res = problem.solve(CVaR(alpha=0.10))

    text = str(res)
    assert "DecisionResult · cvar(0.1) · minimise · best: safe" in text
    assert "expected" in text.splitlines()[1]
    assert "+" in text  # positive loss diff for inferior action

    html_out = res._repr_html_()
    assert "<th>expected</th>" in html_out
    assert "minimise" in html_out


def test_decision_result_bootstrap_nan_ess_not_flagged_as_low() -> None:
    rng = np.random.default_rng(2)
    problem = Decision.from_payoffs(
        {
            "a": rng.normal(0.0, 1.0, size=500),
            "b": rng.normal(5.0, 1.0, size=500),
        }
    )
    median = from_callable(lambda p: p.median(dim="sample"), name="median")
    res = problem.solve(median)

    text = str(res)
    assert "Low ESS" not in text
    assert "—" in text

    html_out = res._repr_html_()
    assert "Low ESS" not in html_out
    assert "wager-muted" in html_out


def test_decision_result_unresolved_margin_and_low_ess_warnings() -> None:
    rng = np.random.default_rng(3)
    # 50 draws -> ESS=50 (< 400) and close means -> unresolved margin (single runner-up)
    problem = Decision.from_payoffs(
        {
            "A": rng.normal(10.0, 3.0, size=50),
            "B": rng.normal(10.1, 3.0, size=50),
        }
    )
    res = problem.solve()
    text = str(res)
    assert "⚠ Unresolved margin: runner-up" in text
    assert "⚠ Low ESS (< 400):" in text

    html_out = res._repr_html_()
    assert "wager-warnings" in html_out
    assert "Unresolved margin: runner-up" in html_out
    assert "Low ESS (&lt; 400):" in html_out
    assert "wager-warn-val" in html_out


def test_decision_result_multiple_unresolved_runner_ups_and_exact_tie() -> None:
    rng = np.random.default_rng(4)
    # Two close runner-ups within 2 SE of winner
    base = rng.normal(10.0, 5.0, size=500)
    problem = Decision.from_payoffs(
        {
            "A": base + rng.normal(0.0, 4.0, size=500),
            "B": base + rng.normal(0.0, 4.0, size=500),
            "C": base + rng.normal(0.0, 4.0, size=500),
        }
    )
    res = problem.solve()
    assert "2 actions within 2\u03c3" in str(res)

    # Exact deterministic tie (diff == 0, diff_se == 0) must NOT warn on margin
    tied = Decision.from_payoffs({"X": np.ones(500), "Y": np.ones(500)}).solve()
    assert "Unresolved margin" not in str(tied)


def test_comparison_result_diverges_and_unanimous_and_tuple_actions() -> None:
    safe = np.full(500, 5.0)
    risky = np.concatenate([np.full(50, -30.0), np.full(450, 10.0)])
    div = Decision.from_payoffs({("tier", 1): safe, ("tier", 2): risky}).compare(
        [ExpectedValue(), MeanCVaR(alpha=0.10, risk_weight=0.5), CVaR(alpha=0.10)]
    )

    text_div = str(div)
    assert "ComparisonResult · maximise · diverges" in text_div
    assert "('tier', 1)" in text_div
    assert "best" in text_div
    assert "*" in text_div

    html_div = div._repr_html_()
    assert "wager-badge-warn" in html_div
    assert "wager-best-cell" in html_div
    assert "<tfoot>" in html_div
    assert "\x1b[" in _rich_ansi(div)

    # Unanimous comparison
    uni = Decision.from_payoffs(
        {"good": np.full(500, 10.0), "bad": np.zeros(500)}
    ).compare([ExpectedValue(), CVaR(alpha=0.10)])
    assert "ComparisonResult · maximise · unanimous: good" in str(uni)
    html_uni = uni._repr_html_()
    assert "unanimous: good" in html_uni
    assert "wager-badge-accent" in html_uni


def test_evpi_result_payoff_loss_and_low_ess() -> None:
    rng = np.random.default_rng(5)
    payoff_evpi = Decision.from_payoffs(
        {
            "A": rng.normal(10.0, 2.0, size=600),
            "B": rng.normal(10.0, 2.0, size=600),
        }
    ).evpi()
    text = str(payoff_evpi)
    assert "EVPI · expected_value · maximise" in text
    assert "Current payoff" in text
    assert "Perfect-info payoff" in text
    assert "Low ESS" not in text
    assert 'class="wager-warnings"' not in payoff_evpi._repr_html_()
    assert "\x1b[" in _rich_ansi(payoff_evpi)

    low_loss_evpi = EVPIResult(
        criterion="cvar(0.05)",
        sense="minimise",
        value=2.5,
        mc_se=0.3,
        ess=120.0,
        current_score=15.0,
        perfect_info_score=12.5,
    )
    text_low = str(low_loss_evpi)
    assert "EVPI · cvar(0.05) · minimise" in text_low
    assert "Current loss" in text_low
    assert "Perfect-info loss" in text_low
    assert "⚠ Low ESS (< 400): ESS = 120" in text_low

    html_low = low_loss_evpi._repr_html_()
    assert "cvar(0.05)" in html_low
    assert "Current loss" in html_low
    assert "wager-warnings" in html_low
    assert "wager-warn-val" in html_low

    boot_evpi = EVPIResult(
        criterion="median",
        sense="maximise",
        value=1.2,
        mc_se=0.1,
        ess=float("nan"),
        current_score=5.0,
        perfect_info_score=6.2,
    )
    assert "Low ESS" not in str(boot_evpi)
    assert "—" in str(boot_evpi)
    html_boot = boot_evpi._repr_html_()
    assert "wager-muted" in html_boot
    assert "Low ESS" not in html_boot


def test_html_escaping_and_rich_markup_safety() -> None:
    evil_action = '<script>alert("x")</script> & [bold]tag[/bold]'
    evil_crit = from_callable(
        lambda p: p.mean(dim="sample"),
        name='<img src=x onerror="1"> [red]crit[/red]',
    )
    da = xr.DataArray(
        np.column_stack([np.linspace(1.0, 2.0, 500), np.linspace(3.0, 4.0, 500)]),
        dims=("sample", "action"),
        coords={"action": [evil_action, "safe"]},
    )
    problem = Decision.from_payoffs(da)
    res = problem.solve(evil_crit)

    # Rich must not interpret `[bold]` / `[red]` as markup; raw text survives
    assert "[bold]tag[/bold]" in str(res)
    assert "[red]crit[/red]" in str(res)

    html_out = res._repr_html_()
    assert "<script>" not in html_out
    assert "<img " not in html_out
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html_out
    assert "&lt;img src=x onerror=&quot;1&quot;&gt;" in html_out

    cmp = problem.compare({evil_crit.name: evil_crit})
    cmp_html = cmp._repr_html_()
    assert "<script>" not in cmp_html
    assert "<img " not in cmp_html
    assert "[red]crit[/red]" in str(cmp)


def test_numeric_formatters_handle_negative_zero_and_nan() -> None:
    assert _fmt_num(-0.0) == "0"
    assert _fmt_num(float("nan")) == "—"
    assert _fmt_se(-0.0) == "0"
    assert _fmt_se(float("nan")) == "—"
    assert _fmt_signed(-0.0) == "0"
    assert _fmt_signed(1.5) == "+1.5"
    assert _fmt_signed(-1.5) == "-1.5"


def test_html_style_injects_qc_core_palette() -> None:
    assert COLORS.oxblood in _HTML_STYLE
    assert COLORS.warning in _HTML_STYLE


def test_decision_and_comparison_display_with_constraints() -> None:
    rng = np.random.default_rng(17)
    # Infeasible action has nearly identical EV (within 2 sigma) to feasible winner,
    # so it must NOT trigger an "Unresolved margin" warning.
    safe = rng.normal(10.0, 1.0, size=600)
    risky_infeasible = np.concatenate([np.full(60, -20.0), rng.normal(13.5, 1.0, 540)])
    problem = Decision.from_payoffs({"safe": safe, "risky": risky_infeasible})
    constraints = [Constraint(CVaR(alpha=0.10), lower=0.0)]

    # Unconstrained renders without feasible column
    unconstrained = problem.solve()
    assert "feasible" not in str(unconstrained)
    assert "<th>feasible</th>" not in unconstrained._repr_html_()

    res = problem.solve(ExpectedValue(), constraints=constraints)
    text = str(res)
    assert "feasible" in text
    assert "yes" in text
    assert "no" in text
    assert "Unresolved margin" not in text

    html_out = res._repr_html_()
    assert "<th>feasible</th>" in html_out
    assert 'class="wager-infeasible"' in html_out
    assert "<td>yes</td>" in html_out
    assert "<td>no</td>" in html_out

    ansi = _rich_ansi(res)
    assert "\x1b[" in ansi
    assert "feasible" in ansi

    cmp = problem.compare([ExpectedValue(), CVaR(alpha=0.10)], constraints=constraints)
    cmp_text = str(cmp)
    assert "feasible" in cmp_text
    assert "yes" in cmp_text
    assert "no" in cmp_text

    cmp_html = cmp._repr_html_()
    assert "<th>feasible</th>" in cmp_html
    assert 'class="wager-infeasible"' in cmp_html
    assert "<td>yes</td>" in cmp_html
    assert "<td>no</td>" in cmp_html
    assert "\x1b[" in _rich_ansi(cmp)


def test_evppi_result_display_warnings_and_r_squared_formats() -> None:
    rng = np.random.default_rng(21)
    belief = Belief.from_mapping(
        {"x": rng.normal(0.0, 2.0, size=600), "y": rng.normal(0.0, 1.0, size=600)}
    )
    dec = Decision(
        belief,
        actions=["zero", "act"],
        payoff=lambda a, d: 0.0 if a == "zero" else d["x"] + d["y"],
    )
    res = dec.evppi("x")
    text = str(res)
    assert "EVPPI · x · maximise" in text
    assert "Current payoff" in text
    assert "Partial-info payoff" in text
    assert "OOF R²" in text
    assert "act:" in text
    assert "Low ESS" not in text
    assert "\x1b[" in _rich_ansi(res)
    html_out = res._repr_html_()
    assert "EVPPI" in html_out
    assert 'class="wager-warnings"' not in html_out

    # Loss framing + low ESS + high predictor dimension + >3 actions R² range
    many_r2 = xr.DataArray(
        [0.2, 0.5, 0.7, 0.85],
        dims=("action",),
        coords={"action": ["a", "b", "c", "d"]},
    )
    warn_res = EVPPIResult(
        params=("p1", "p2"),
        sense="minimise",
        smoother="penalised_spline(k=10)",
        value=1.5,
        mc_se=0.2,
        ess=150.0,
        current_score=10.0,
        partial_info_score=8.5,
        r_squared=many_r2,
        n_folds=4,
        n_features=8,
    )
    warn_text = str(warn_res)
    assert "EVPPI · p1, p2 · minimise" in warn_text
    assert "Current loss" in warn_text
    assert "Partial-info loss" in warn_text
    assert "0.20 to 0.85" in warn_text
    assert "Low ESS (< 400): ESS = 150" in warn_text
    assert "High predictor dimension (8 features)" in warn_text

    warn_html = warn_res._repr_html_()
    assert "wager-warnings" in warn_html
    assert "wager-warn-val" in warn_html
    assert "0.20 to 0.85" in warn_html

    # NaN ESS and all-constant actions (all-NaN R²) render muted dashes, no warnings
    nan_res = EVPPIResult(
        params=("z",),
        sense="maximise",
        smoother="custom",
        value=0.0,
        mc_se=0.0,
        ess=float("nan"),
        current_score=5.0,
        partial_info_score=5.0,
        r_squared=xr.DataArray([np.nan], dims=("action",), coords={"action": ["a"]}),
        n_folds=5,
        n_features=1,
    )
    assert "—" in str(nan_res)
    assert "Low ESS" not in str(nan_res)
    nan_html = nan_res._repr_html_()
    assert "wager-muted" in nan_html
    assert 'class="wager-warnings"' not in nan_html


def test_evsi_result_display_with_and_without_enbs() -> None:
    r2 = xr.DataArray([0.4, 0.7], dims=("action",), coords={"action": ["a", "b"]})
    pos_enbs = EVSIResult(
        sense="maximise",
        smoother="penalised_spline(k=10)",
        value=2.5,
        mc_se=0.15,
        ess=800.0,
        current_score=10.0,
        sample_info_score=12.5,
        cost=1.0,
        net_benefit=1.5,
        r_squared=r2,
        n_folds=4,
        n_features=1,
    )
    text = str(pos_enbs)
    assert "EVSI · maximise" in text
    assert "Study cost" in text
    assert "ENBS" in text
    assert "+1.5" in text
    assert "Sample-info payoff" in text
    assert "Low ESS" not in text
    assert "\x1b[" in _rich_ansi(pos_enbs)
    html_out = pos_enbs._repr_html_()
    assert "ENBS" in html_out
    assert "Study cost" in html_out
    assert 'class="wager-warnings"' not in html_out

    # Negative ENBS + loss framing + low ESS + NaN ESS branch
    neg_loss = EVSIResult(
        sense="minimise",
        smoother="penalised_spline(k=10)",
        value=0.4,
        mc_se=0.1,
        ess=120.0,
        current_score=20.0,
        sample_info_score=19.6,
        cost=1.0,
        net_benefit=-0.6,
        r_squared=r2,
        n_folds=4,
        n_features=2,
    )
    neg_text = str(neg_loss)
    assert "EVSI · minimise" in neg_text
    assert "-0.6" in neg_text
    assert "Sample-info loss" in neg_text
    assert "Low ESS (< 400): ESS = 120" in neg_text
    assert "wager-warn-val" in neg_loss._repr_html_()

    no_cost_nan = EVSIResult(
        sense="maximise",
        smoother="custom",
        value=0.8,
        mc_se=0.1,
        ess=float("nan"),
        current_score=5.0,
        sample_info_score=5.8,
        r_squared=r2,
        n_folds=5,
        n_features=1,
    )
    assert "Study cost" not in str(no_cost_nan)
    assert "ENBS" not in str(no_cost_nan)
    assert "wager-muted" in no_cost_nan._repr_html_()
