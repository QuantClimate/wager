"""Terminal (Rich) and notebook (semantic HTML) renderers for wager results."""

from __future__ import annotations

import html
import io
from typing import TYPE_CHECKING, Any

import numpy as np
from qc_core import COLORS
from rich import box
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from wager.config import Constants as C

if TYPE_CHECKING:
    from wager.decision import ComparisonResult, DecisionResult
    from wager.voi import EVPIResult, EVPPIResult, EVSIResult


_HTML_STYLE = f"""<style>
.wager-result{{
  font-family:var(--sy-f-sys,system-ui,-apple-system,sans-serif);
  font-size:.875rem;line-height:1.45;margin:.5rem 0;max-width:100%
}}
.wager-header{{
  display:flex;flex-wrap:wrap;align-items:baseline;gap:.4rem .6rem;margin-bottom:.45rem
}}
.wager-title{{font-weight:650;letter-spacing:-.01em}}
.wager-badge{{
  font-size:.78rem;padding:.1rem .45rem;border-radius:999px;
  background:rgba(128,128,128,.14);white-space:nowrap
}}
.wager-badge-accent{{
  background:var(--crimson-3,color-mix(in srgb,{COLORS.oxblood} 13%,transparent));
  color:var(--crimson-11,var(--crimson-9,{COLORS.oxblood}));font-weight:600
}}
.wager-badge-warn{{
  background:color-mix(in srgb,{COLORS.warning} 16%,transparent);
  color:{COLORS.warning};font-weight:600
}}
.wager-scroll{{overflow-x:auto}}
.wager-result table{{
  border-collapse:collapse;margin:0;width:auto;font-variant-numeric:tabular-nums
}}
.wager-result th,.wager-result td{{
  padding:.35rem .7rem;border:none;text-align:right;white-space:nowrap
}}
.wager-result th:first-child,.wager-result td:first-child{{text-align:left}}
.wager-result thead th{{
  border-top:1.5px solid rgba(128,128,128,.35);
  border-bottom:1px solid rgba(128,128,128,.35);font-weight:600;font-size:.82rem
}}
.wager-result tbody tr:last-child td{{border-bottom:1.5px solid rgba(128,128,128,.35)}}
.wager-result tfoot td{{
  border-bottom:1.5px solid rgba(128,128,128,.35);font-weight:600;font-size:.83rem
}}
.wager-best{{
  background:var(--crimson-3,color-mix(in srgb,{COLORS.oxblood} 10%,transparent))
}}
.wager-best td:first-child{{
  box-shadow:inset 3px 0 0 var(--crimson-9,{COLORS.oxblood});font-weight:650
}}
.wager-best-cell{{
  background:var(--crimson-3,color-mix(in srgb,{COLORS.oxblood} 10%,transparent));
  font-weight:650
}}
.wager-star{{color:var(--crimson-9,{COLORS.oxblood});font-weight:700;margin-right:.25rem}}
.wager-se{{opacity:.65;font-weight:400}}
.wager-muted{{opacity:.55}}
.wager-infeasible{{opacity:.55}}
.wager-warn-val{{color:{COLORS.warning};font-weight:600}}
.wager-warnings{{
  margin-top:.45rem;padding:.35rem .65rem;border-left:3px solid {COLORS.warning};
  background:color-mix(in srgb,{COLORS.warning} 10%,transparent);
  border-radius:0 4px 4px 0;font-size:.82rem
}}
.wager-warnings div+div{{margin-top:.2rem}}
.wager-evpi-table tbody tr:first-child td{{
  border-top:1.5px solid rgba(128,128,128,.35)
}}
.wager-evpi-key{{font-weight:500;opacity:.85;padding-right:1.5rem}}
</style>"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _norm_zero(val: float) -> float:
    return 0.0 if val == 0.0 else float(val)


def _fmt_num(val: float) -> str:
    if not np.isfinite(val):
        return "—"
    return f"{_norm_zero(val):.4g}"


def _fmt_se(val: float) -> str:
    if not np.isfinite(val):
        return "—"
    return f"{_norm_zero(val):.3g}"


def _fmt_signed(val: float) -> str:
    v = _norm_zero(val)
    return "0" if v == 0.0 else f"{v:+.4g}"


def _fmt_prob(val: float) -> str:
    return f"{100.0 * val:.1f}%"


def _fmt_ess(val: float) -> str:
    if not np.isfinite(val):
        return "—"
    return f"{val:.0f}"


def _is_low_ess(val: float) -> bool:
    return bool(np.isfinite(val) and val < C.MIN_ESS_WARNING)


def _rich_val_se(val_str: str, se_str: str, *, bold: bool = False) -> Text:
    return Text.assemble(
        (val_str, "bold" if bold else ""),
        (f" ± {se_str}", "dim"),
    )


def _html_val_se(val_str: str, se_str: str) -> str:
    return f'{_esc(val_str)}<span class="wager-se"> ± {_esc(se_str)}</span>'


def _decision_warnings(result: DecisionResult) -> tuple[str, ...]:
    actions = list(result.table.coords[C.ACTION_DIM].values)
    diffs = np.asarray(result.table["diff"].values, dtype=np.float64)
    diff_se = np.asarray(result.table["diff_se"].values, dtype=np.float64)
    ess = np.asarray(result.table["ess"].values, dtype=np.float64)
    feasible = (
        np.asarray(result.table["feasible"].values, dtype=bool)
        if "feasible" in result.table
        else None
    )

    warnings: list[str] = []
    close: list[tuple[float, Any, float, float]] = []
    for idx, action in enumerate(actions):
        if action == result.best_action:
            continue
        if feasible is not None and not bool(feasible[idx]):
            continue
        se = float(diff_se[idx])
        d = float(diffs[idx])
        if se > 0.0 and abs(d) < C.MARGIN_Z_WARNING * se:
            close.append((abs(d), action, d, se))

    if close:
        close.sort(key=lambda item: item[0])
        _, runner, d, se = close[0]
        z = f"{C.MARGIN_Z_WARNING:g}"
        diff_txt = f"{_fmt_signed(d)} ± {_fmt_se(se)}"
        if len(close) == 1:
            warnings.append(
                f"Unresolved margin: runner-up {runner!s} is within {z}\u03c3 of "
                f"{result.best_action!s} (diff = {diff_txt})."
            )
        else:
            warnings.append(
                f"Unresolved margin: {len(close)} actions within {z}\u03c3 of "
                f"{result.best_action!s}; closest is {runner!s} (diff = {diff_txt})."
            )

    low = [
        (action, float(ess[idx]))
        for idx, action in enumerate(actions)
        if _is_low_ess(float(ess[idx]))
    ]
    if low:
        items = ", ".join(f"{act!s} (ESS = {_fmt_ess(e)})" for act, e in low)
        warnings.append(
            f"Low ESS (< {C.MIN_ESS_WARNING:g}): {items}. "
            "Consider more posterior draws."
        )
    return tuple(warnings)


def _evpi_warnings(result: EVPIResult) -> tuple[str, ...]:
    if _is_low_ess(result.ess):
        return (
            f"Low ESS (< {C.MIN_ESS_WARNING:g}): ESS = {_fmt_ess(result.ess)}. "
            "Consider more posterior draws.",
        )
    return ()


def _evppi_warnings(result: EVPPIResult | EVSIResult) -> tuple[str, ...]:
    warnings: list[str] = []
    if _is_low_ess(result.ess):
        warnings.append(
            f"Low ESS (< {C.MIN_ESS_WARNING:g}): ESS = {_fmt_ess(result.ess)}. "
            "Consider more posterior draws."
        )
    if result.n_features > C.MAX_INTERACTION_DIM and result.smoother.startswith(
        "penalised_spline"
    ):
        warnings.append(
            f"High predictor dimension ({result.n_features} features): additive "
            "spline omits interactions; consider a custom Smoother."
        )
    return tuple(warnings)


def _fmt_r_squared_summary(result: EVPPIResult | EVSIResult) -> str:
    actions = list(result.r_squared.coords[C.ACTION_DIM].values)
    vals = np.asarray(result.r_squared.values, dtype=np.float64)
    finite = [
        (act, float(v)) for act, v in zip(actions, vals, strict=True) if np.isfinite(v)
    ]
    if not finite:
        return "—"
    if len(finite) <= 3:
        return ", ".join(f"{act!s}: {v:.2f}" for act, v in finite)
    r2_nums = [v for _, v in finite]
    return f"{min(r2_nums):.2f} to {max(r2_nums):.2f}"


def _warning_renderables(warnings: tuple[str, ...]) -> list[Text]:
    return [Text.assemble(("⚠ ", "bold yellow"), (msg, "yellow")) for msg in warnings]


def _warnings_html(warnings: tuple[str, ...]) -> str:
    if not warnings:
        return ""
    lines = "".join(f"<div>⚠ {_esc(msg)}</div>" for msg in warnings)
    return f'<div class="wager-warnings">{lines}</div>'


def render_plain(renderable: RenderableType) -> str:
    """Render a Rich object to clean, unstyled text without unintended wrapping."""
    probe = Console(
        file=io.StringIO(),
        force_terminal=False,
        no_color=True,
        color_system=None,
        width=C.MAX_PLAIN_WIDTH,
        legacy_windows=False,
    )
    width = max(C.DEFAULT_PLAIN_WIDTH, probe.measure(renderable).maximum)
    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=False,
        no_color=True,
        color_system=None,
        width=width,
        legacy_windows=False,
    )
    console.print(renderable)
    lines = [line.rstrip() for line in buf.getvalue().splitlines()]
    return "\n".join(lines).rstrip("\n")


def build_decision_renderable(result: DecisionResult) -> Group:
    """Build Rich renderable for :class:`wager.DecisionResult`."""
    show_expected = result.criterion != C.EXPECTED_VALUE_NAME
    has_feasible = "feasible" in result.table
    header = Text.assemble(
        ("DecisionResult", "bold"),
        (" · ", "dim"),
        (result.criterion, ""),
        (" · ", "dim"),
        (result.sense, ""),
        (" · best: ", "dim"),
        (str(result.best_action), "bold green"),
    )

    table = Table(
        box=box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        header_style="bold",
        expand=False,
    )
    table.add_column(f"  {C.ACTION_DIM}", justify="left", no_wrap=True)
    table.add_column("score ± se", justify="right", no_wrap=True)
    table.add_column("diff ± se", justify="right", no_wrap=True)
    if show_expected:
        table.add_column("expected", justify="right", no_wrap=True)
    table.add_column("regret", justify="right", no_wrap=True)
    table.add_column("P(best)", justify="right", no_wrap=True)
    table.add_column("ESS", justify="right", no_wrap=True)
    if has_feasible:
        table.add_column("feasible", justify="right", no_wrap=True)

    actions = list(result.table.coords[C.ACTION_DIM].values)
    scores = np.asarray(result.table["score"].values, dtype=np.float64)
    mc_se = np.asarray(result.table["mc_se"].values, dtype=np.float64)
    diffs = np.asarray(result.table["diff"].values, dtype=np.float64)
    diff_se = np.asarray(result.table["diff_se"].values, dtype=np.float64)
    expected = np.asarray(result.table["expected"].values, dtype=np.float64)
    regret = np.asarray(result.table["expected_regret"].values, dtype=np.float64)
    prob_best = np.asarray(result.table["prob_best"].values, dtype=np.float64)
    ess = np.asarray(result.table["ess"].values, dtype=np.float64)
    feasible = (
        np.asarray(result.table["feasible"].values, dtype=bool)
        if has_feasible
        else None
    )

    for idx, action in enumerate(actions):
        is_best = bool(action == result.best_action)
        is_feasible = bool(feasible[idx]) if feasible is not None else True
        act_style = "bold" if is_best else ("" if is_feasible else "dim")
        act_cell = Text.assemble(
            ("* ", "bold green") if is_best else ("  ", ""),
            (str(action), act_style),
        )
        score_cell = _rich_val_se(
            _fmt_num(float(scores[idx])), _fmt_se(float(mc_se[idx])), bold=is_best
        )
        diff_cell = (
            Text("—", style="dim")
            if is_best
            else _rich_val_se(
                _fmt_signed(float(diffs[idx])), _fmt_se(float(diff_se[idx]))
            )
        )
        ess_val = float(ess[idx])
        ess_style = (
            "yellow"
            if _is_low_ess(ess_val)
            else ("dim" if not np.isfinite(ess_val) else "")
        )
        row: list[RenderableType] = [act_cell, score_cell, diff_cell]
        if show_expected:
            row.append(Text(_fmt_num(float(expected[idx]))))
        row.extend(
            [
                Text(_fmt_num(float(regret[idx]))),
                Text(_fmt_prob(float(prob_best[idx]))),
                Text(_fmt_ess(ess_val), style=ess_style),
            ]
        )
        if has_feasible:
            row.append(
                Text("yes", style="green")
                if is_feasible
                else Text("no", style="dim red")
            )
        table.add_row(*row)

    parts: list[RenderableType] = [
        header,
        table,
        *_warning_renderables(_decision_warnings(result)),
    ]
    return Group(*parts)


def format_decision_html(result: DecisionResult) -> str:
    """Render :class:`wager.DecisionResult` as self-contained semantic HTML."""
    show_expected = result.criterion != C.EXPECTED_VALUE_NAME
    has_feasible = "feasible" in result.table
    cols = [C.ACTION_DIM, "score ± se", "diff ± se"]
    if show_expected:
        cols.append("expected")
    cols.extend(["regret", "P(best)", "ESS"])
    if has_feasible:
        cols.append("feasible")
    thead = "".join(f"<th>{_esc(c)}</th>" for c in cols)

    actions = list(result.table.coords[C.ACTION_DIM].values)
    scores = np.asarray(result.table["score"].values, dtype=np.float64)
    mc_se = np.asarray(result.table["mc_se"].values, dtype=np.float64)
    diffs = np.asarray(result.table["diff"].values, dtype=np.float64)
    diff_se = np.asarray(result.table["diff_se"].values, dtype=np.float64)
    expected = np.asarray(result.table["expected"].values, dtype=np.float64)
    regret = np.asarray(result.table["expected_regret"].values, dtype=np.float64)
    prob_best = np.asarray(result.table["prob_best"].values, dtype=np.float64)
    ess = np.asarray(result.table["ess"].values, dtype=np.float64)
    feasible = (
        np.asarray(result.table["feasible"].values, dtype=bool)
        if has_feasible
        else None
    )

    rows_html: list[str] = []
    for idx, action in enumerate(actions):
        is_best = bool(action == result.best_action)
        is_feasible = bool(feasible[idx]) if feasible is not None else True
        if is_best:
            row_cls = ' class="wager-best"'
        elif not is_feasible:
            row_cls = ' class="wager-infeasible"'
        else:
            row_cls = ""
        star = '<span class="wager-star">★</span>' if is_best else ""
        score_td = _html_val_se(
            _fmt_num(float(scores[idx])), _fmt_se(float(mc_se[idx]))
        )
        diff_td = (
            '<span class="wager-muted">—</span>'
            if is_best
            else _html_val_se(
                _fmt_signed(float(diffs[idx])), _fmt_se(float(diff_se[idx]))
            )
        )
        ess_val = float(ess[idx])
        ess_str = _esc(_fmt_ess(ess_val))
        if _is_low_ess(ess_val):
            ess_td = f'<span class="wager-warn-val">{ess_str}</span>'
        elif not np.isfinite(ess_val):
            ess_td = f'<span class="wager-muted">{ess_str}</span>'
        else:
            ess_td = ess_str

        cells = [
            f"<td>{star}{_esc(action)}</td>",
            f"<td>{score_td}</td>",
            f"<td>{diff_td}</td>",
        ]
        if show_expected:
            cells.append(f"<td>{_esc(_fmt_num(float(expected[idx])))}</td>")
        cells.extend(
            [
                f"<td>{_esc(_fmt_num(float(regret[idx])))}</td>",
                f"<td>{_esc(_fmt_prob(float(prob_best[idx])))}</td>",
                f"<td>{ess_td}</td>",
            ]
        )
        if has_feasible:
            cells.append("<td>yes</td>" if is_feasible else "<td>no</td>")
        rows_html.append(f"<tr{row_cls}>{''.join(cells)}</tr>")

    best_badge = f"best: {_esc(result.best_action)}"
    header_html = (
        '<div class="wager-header">'
        '<span class="wager-title">DecisionResult</span>'
        f'<span class="wager-badge">{_esc(result.criterion)}</span>'
        f'<span class="wager-badge">{_esc(result.sense)}</span>'
        f'<span class="wager-badge wager-badge-accent">{best_badge}</span>'
        "</div>"
    )
    return (
        f'<div class="wager-result">{_HTML_STYLE}{header_html}'
        f'<div class="wager-scroll"><table><thead><tr>{thead}</tr></thead>'
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
        f"{_warnings_html(_decision_warnings(result))}</div>"
    )


def build_comparison_renderable(result: ComparisonResult) -> Group:
    """Build Rich renderable for :class:`wager.ComparisonResult`."""
    criteria = list(result.winners.keys())
    if result.unanimous and criteria:
        sole_winner = result.winners[criteria[0]]
        status_text = (f"unanimous: {sole_winner!s}", "bold green")
    else:
        status_text = ("diverges", "bold yellow")

    header = Text.assemble(
        ("ComparisonResult", "bold"),
        (" · ", "dim"),
        (result.sense, ""),
        (" · ", "dim"),
        status_text,
    )

    table = Table(
        box=box.SIMPLE,
        show_edge=False,
        pad_edge=False,
        header_style="bold",
        show_footer=True,
        footer_style="bold",
        expand=False,
    )
    has_feasible = "feasible" in result.table
    table.add_column(C.ACTION_DIM, footer="best", justify="left", no_wrap=True)
    for crit in criteria:
        table.add_column(
            Text(crit),
            footer=Text(str(result.winners[crit]), style="bold green"),
            justify="right",
            no_wrap=True,
        )
    if has_feasible:
        table.add_column("feasible", footer="", justify="right", no_wrap=True)

    actions = list(result.table.coords[C.ACTION_DIM].values)
    scores = np.asarray(
        result.table["score"].transpose(C.CRITERION_DIM, C.ACTION_DIM).values,
        dtype=np.float64,
    )
    mc_se = np.asarray(
        result.table["mc_se"].transpose(C.CRITERION_DIM, C.ACTION_DIM).values,
        dtype=np.float64,
    )
    feasible = (
        np.asarray(
            result.table["feasible"].isel({C.CRITERION_DIM: 0}).values, dtype=bool
        )
        if has_feasible
        else None
    )

    for a_idx, action in enumerate(actions):
        is_feasible = bool(feasible[a_idx]) if feasible is not None else True
        row: list[RenderableType] = [
            Text(str(action), style="" if is_feasible else "dim")
        ]
        for c_idx, crit in enumerate(criteria):
            is_winner = bool(action == result.winners[crit])
            val_s = _fmt_num(float(scores[c_idx, a_idx]))
            se_s = _fmt_se(float(mc_se[c_idx, a_idx]))
            if is_winner:
                cell = Text.assemble(
                    ("* ", "bold green"),
                    (val_s, "bold"),
                    (f" ± {se_s}", "dim"),
                )
            else:
                cell = _rich_val_se(val_s, se_s)
            row.append(cell)
        if has_feasible:
            row.append(
                Text("yes", style="green")
                if is_feasible
                else Text("no", style="dim red")
            )
        table.add_row(*row)

    return Group(header, table)


def format_comparison_html(result: ComparisonResult) -> str:
    """Render :class:`wager.ComparisonResult` as self-contained semantic HTML."""
    criteria = list(result.winners.keys())
    if result.unanimous and criteria:
        sole_winner = result.winners[criteria[0]]
        status_badge = (
            f'<span class="wager-badge wager-badge-accent">'
            f"unanimous: {_esc(sole_winner)}</span>"
        )
    else:
        status_badge = '<span class="wager-badge wager-badge-warn">diverges</span>'

    header_html = (
        '<div class="wager-header">'
        '<span class="wager-title">ComparisonResult</span>'
        f'<span class="wager-badge">{_esc(result.sense)}</span>'
        f"{status_badge}</div>"
    )

    has_feasible = "feasible" in result.table
    thead = f"<th>{_esc(C.ACTION_DIM)}</th>" + "".join(
        f"<th>{_esc(crit)}</th>" for crit in criteria
    )
    tfoot = "<td>best</td>" + "".join(
        f"<td>{_esc(result.winners[crit])}</td>" for crit in criteria
    )
    if has_feasible:
        thead += "<th>feasible</th>"
        tfoot += "<td></td>"

    actions = list(result.table.coords[C.ACTION_DIM].values)
    scores = np.asarray(
        result.table["score"].transpose(C.CRITERION_DIM, C.ACTION_DIM).values,
        dtype=np.float64,
    )
    mc_se = np.asarray(
        result.table["mc_se"].transpose(C.CRITERION_DIM, C.ACTION_DIM).values,
        dtype=np.float64,
    )
    feasible = (
        np.asarray(
            result.table["feasible"].isel({C.CRITERION_DIM: 0}).values, dtype=bool
        )
        if has_feasible
        else None
    )

    rows_html: list[str] = []
    for a_idx, action in enumerate(actions):
        is_feasible = bool(feasible[a_idx]) if feasible is not None else True
        row_cls = "" if is_feasible else ' class="wager-infeasible"'
        cells = [f"<td>{_esc(action)}</td>"]
        for c_idx, crit in enumerate(criteria):
            is_winner = bool(action == result.winners[crit])
            val_html = _html_val_se(
                _fmt_num(float(scores[c_idx, a_idx])),
                _fmt_se(float(mc_se[c_idx, a_idx])),
            )
            if is_winner:
                cells.append(
                    f'<td class="wager-best-cell"><span class="wager-star">★</span>'
                    f"{val_html}</td>"
                )
            else:
                cells.append(f"<td>{val_html}</td>")
        if has_feasible:
            cells.append("<td>yes</td>" if is_feasible else "<td>no</td>")
        rows_html.append(f"<tr{row_cls}>{''.join(cells)}</tr>")

    return (
        f'<div class="wager-result">{_HTML_STYLE}{header_html}'
        f'<div class="wager-scroll"><table><thead><tr>{thead}</tr></thead>'
        f"<tbody>{''.join(rows_html)}</tbody>"
        f"<tfoot><tr>{tfoot}</tr></tfoot></table></div></div>"
    )


def build_evpi_renderable(result: EVPIResult) -> Group:
    """Build Rich renderable for :class:`wager.EVPIResult`."""
    label = "payoff" if result.sense == "maximise" else "loss"
    header = Text.assemble(
        ("EVPI", "bold"),
        (" · ", "dim"),
        (result.criterion, ""),
        (" · ", "dim"),
        (result.sense, ""),
    )

    table = Table(
        box=None,
        show_header=False,
        show_edge=False,
        pad_edge=False,
        padding=(0, 2, 0, 0),
        expand=False,
    )
    table.add_column("metric", justify="left", no_wrap=True, style="dim")
    table.add_column("value", justify="right", no_wrap=True)

    table.add_row(
        Text("EVPI", style="bold"),
        _rich_val_se(_fmt_num(result.value), _fmt_se(result.mc_se), bold=True),
    )
    table.add_row(f"Current {label}", Text(_fmt_num(result.current_score)))
    table.add_row(f"Perfect-info {label}", Text(_fmt_num(result.perfect_info_score)))
    ess_style = (
        "yellow"
        if _is_low_ess(result.ess)
        else ("dim" if not np.isfinite(result.ess) else "")
    )
    table.add_row("ESS", Text(_fmt_ess(result.ess), style=ess_style))

    card = Panel.fit(
        table,
        title=header,
        title_align="left",
        box=box.ROUNDED,
        border_style="dim",
        padding=(0, 1),
    )
    parts: list[RenderableType] = [card, *_warning_renderables(_evpi_warnings(result))]
    return Group(*parts)


def format_evpi_html(result: EVPIResult) -> str:
    """Render :class:`wager.EVPIResult` as self-contained semantic HTML."""
    label = "payoff" if result.sense == "maximise" else "loss"
    header_html = (
        '<div class="wager-header">'
        '<span class="wager-title">EVPI</span>'
        f'<span class="wager-badge">{_esc(result.criterion)}</span>'
        f'<span class="wager-badge">{_esc(result.sense)}</span>'
        "</div>"
    )
    ess_str = _esc(_fmt_ess(result.ess))
    if _is_low_ess(result.ess):
        ess_td = f'<span class="wager-warn-val">{ess_str}</span>'
    elif not np.isfinite(result.ess):
        ess_td = f'<span class="wager-muted">{ess_str}</span>'
    else:
        ess_td = ess_str
    evpi_val = _html_val_se(_fmt_num(result.value), _fmt_se(result.mc_se))
    rows = [
        ("EVPI", f"<strong>{evpi_val}</strong>"),
        (f"Current {label}", _esc(_fmt_num(result.current_score))),
        (f"Perfect-info {label}", _esc(_fmt_num(result.perfect_info_score))),
        ("ESS", ess_td),
    ]
    body = "".join(
        f'<tr><td class="wager-evpi-key">{_esc(k)}</td><td>{v}</td></tr>'
        for k, v in rows
    )
    return (
        f'<div class="wager-result">{_HTML_STYLE}{header_html}'
        f'<div class="wager-scroll"><table class="wager-evpi-table">'
        f"<tbody>{body}</tbody></table></div>"
        f"{_warnings_html(_evpi_warnings(result))}</div>"
    )


def build_evppi_renderable(result: EVPPIResult) -> Group:
    """Build Rich renderable for :class:`wager.EVPPIResult`."""
    label = "payoff" if result.sense == "maximise" else "loss"
    params_label = ", ".join(result.params)
    header = Text.assemble(
        ("EVPPI", "bold"),
        (" · ", "dim"),
        (params_label, ""),
        (" · ", "dim"),
        (result.sense, ""),
    )

    table = Table(
        box=None,
        show_header=False,
        show_edge=False,
        pad_edge=False,
        padding=(0, 2, 0, 0),
        expand=False,
    )
    table.add_column("metric", justify="left", no_wrap=True, style="dim")
    table.add_column("value", justify="right", no_wrap=True)

    table.add_row(
        Text("EVPPI", style="bold"),
        _rich_val_se(_fmt_num(result.value), _fmt_se(result.mc_se), bold=True),
    )
    table.add_row(f"Current {label}", Text(_fmt_num(result.current_score)))
    table.add_row(f"Partial-info {label}", Text(_fmt_num(result.partial_info_score)))
    ess_style = (
        "yellow"
        if _is_low_ess(result.ess)
        else ("dim" if not np.isfinite(result.ess) else "")
    )
    table.add_row("ESS", Text(_fmt_ess(result.ess), style=ess_style))
    table.add_row(
        "Smoother",
        Text(f"{result.smoother} ({result.n_folds} folds)", style="dim"),
    )
    table.add_row("OOF R²", Text(_fmt_r_squared_summary(result)))

    card = Panel.fit(
        table,
        title=header,
        title_align="left",
        box=box.ROUNDED,
        border_style="dim",
        padding=(0, 1),
    )
    parts: list[RenderableType] = [
        card,
        *_warning_renderables(_evppi_warnings(result)),
    ]
    return Group(*parts)


def format_evppi_html(result: EVPPIResult) -> str:
    """Render :class:`wager.EVPPIResult` as self-contained semantic HTML."""
    label = "payoff" if result.sense == "maximise" else "loss"
    params_label = ", ".join(result.params)
    header_html = (
        '<div class="wager-header">'
        '<span class="wager-title">EVPPI</span>'
        f'<span class="wager-badge">{_esc(params_label)}</span>'
        f'<span class="wager-badge">{_esc(result.sense)}</span>'
        "</div>"
    )
    ess_str = _esc(_fmt_ess(result.ess))
    if _is_low_ess(result.ess):
        ess_td = f'<span class="wager-warn-val">{ess_str}</span>'
    elif not np.isfinite(result.ess):
        ess_td = f'<span class="wager-muted">{ess_str}</span>'
    else:
        ess_td = ess_str
    evppi_val = _html_val_se(_fmt_num(result.value), _fmt_se(result.mc_se))
    smoother_txt = f"{result.smoother} ({result.n_folds} folds)"
    rows = [
        ("EVPPI", f"<strong>{evppi_val}</strong>"),
        (f"Current {label}", _esc(_fmt_num(result.current_score))),
        (f"Partial-info {label}", _esc(_fmt_num(result.partial_info_score))),
        ("ESS", ess_td),
        ("Smoother", f'<span class="wager-muted">{_esc(smoother_txt)}</span>'),
        ("OOF R²", _esc(_fmt_r_squared_summary(result))),
    ]
    body = "".join(
        f'<tr><td class="wager-evpi-key">{_esc(k)}</td><td>{v}</td></tr>'
        for k, v in rows
    )
    return (
        f'<div class="wager-result">{_HTML_STYLE}{header_html}'
        f'<div class="wager-scroll"><table class="wager-evpi-table">'
        f"<tbody>{body}</tbody></table></div>"
        f"{_warnings_html(_evppi_warnings(result))}</div>"
    )


def build_evsi_renderable(result: EVSIResult) -> Group:
    """Build Rich renderable for :class:`wager.EVSIResult`."""
    label = "payoff" if result.sense == "maximise" else "loss"
    header = Text.assemble(
        ("EVSI", "bold"),
        (" · ", "dim"),
        (result.sense, ""),
    )

    table = Table(
        box=None,
        show_header=False,
        show_edge=False,
        pad_edge=False,
        padding=(0, 2, 0, 0),
        expand=False,
    )
    table.add_column("metric", justify="left", no_wrap=True, style="dim")
    table.add_column("value", justify="right", no_wrap=True)

    table.add_row(
        Text("EVSI", style="bold"),
        _rich_val_se(_fmt_num(result.value), _fmt_se(result.mc_se), bold=True),
    )
    if result.cost is not None and result.net_benefit is not None:
        table.add_row("Study cost", Text(_fmt_num(result.cost)))
        enbs_style = "bold green" if result.net_benefit > 0.0 else "yellow"
        table.add_row(
            Text("ENBS", style="bold"),
            Text.assemble(
                (_fmt_signed(result.net_benefit), enbs_style),
                (f" ± {_fmt_se(result.mc_se)}", "dim"),
            ),
        )
    table.add_row(f"Current {label}", Text(_fmt_num(result.current_score)))
    table.add_row(f"Sample-info {label}", Text(_fmt_num(result.sample_info_score)))
    ess_style = (
        "yellow"
        if _is_low_ess(result.ess)
        else ("dim" if not np.isfinite(result.ess) else "")
    )
    table.add_row("ESS", Text(_fmt_ess(result.ess), style=ess_style))
    table.add_row(
        "Smoother",
        Text(f"{result.smoother} ({result.n_folds} folds)", style="dim"),
    )
    table.add_row("OOF R²", Text(_fmt_r_squared_summary(result)))

    card = Panel.fit(
        table,
        title=header,
        title_align="left",
        box=box.ROUNDED,
        border_style="dim",
        padding=(0, 1),
    )
    parts: list[RenderableType] = [
        card,
        *_warning_renderables(_evppi_warnings(result)),
    ]
    return Group(*parts)


def format_evsi_html(result: EVSIResult) -> str:
    """Render :class:`wager.EVSIResult` as self-contained semantic HTML."""
    label = "payoff" if result.sense == "maximise" else "loss"
    header_html = (
        '<div class="wager-header">'
        '<span class="wager-title">EVSI</span>'
        f'<span class="wager-badge">{_esc(result.sense)}</span>'
        "</div>"
    )
    ess_str = _esc(_fmt_ess(result.ess))
    if _is_low_ess(result.ess):
        ess_td = f'<span class="wager-warn-val">{ess_str}</span>'
    elif not np.isfinite(result.ess):
        ess_td = f'<span class="wager-muted">{ess_str}</span>'
    else:
        ess_td = ess_str
    evsi_val = _html_val_se(_fmt_num(result.value), _fmt_se(result.mc_se))
    smoother_txt = f"{result.smoother} ({result.n_folds} folds)"
    rows: list[tuple[str, str]] = [("EVSI", f"<strong>{evsi_val}</strong>")]
    if result.cost is not None and result.net_benefit is not None:
        enbs_html = _html_val_se(_fmt_signed(result.net_benefit), _fmt_se(result.mc_se))
        rows.append(("Study cost", _esc(_fmt_num(result.cost))))
        rows.append(("ENBS", f"<strong>{enbs_html}</strong>"))
    rows.extend(
        [
            (f"Current {label}", _esc(_fmt_num(result.current_score))),
            (f"Sample-info {label}", _esc(_fmt_num(result.sample_info_score))),
            ("ESS", ess_td),
            ("Smoother", f'<span class="wager-muted">{_esc(smoother_txt)}</span>'),
            ("OOF R²", _esc(_fmt_r_squared_summary(result))),
        ]
    )
    body = "".join(
        f'<tr><td class="wager-evpi-key">{_esc(k)}</td><td>{v}</td></tr>'
        for k, v in rows
    )
    return (
        f'<div class="wager-result">{_HTML_STYLE}{header_html}'
        f'<div class="wager-scroll"><table class="wager-evpi-table">'
        f"<tbody>{body}</tbody></table></div>"
        f"{_warnings_html(_evppi_warnings(result))}</div>"
    )
