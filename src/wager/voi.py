"""Value of Information estimators."""

from __future__ import annotations

import math

import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rich.console import Console, ConsoleOptions, RenderResult

from wager._dims import require_finite, stack_samples
from wager._display import build_evpi_renderable, format_evpi_html, render_plain
from wager._uncertainty import paired_diff_uncertainty
from wager.config import Constants as C
from wager.criteria import CashInvariantCriterion, Criterion, ExpectedValue
from wager.types import Sense


class EVPIResult(BaseModel):
    """Value of Perfect Information estimate under a cash-invariant criterion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    criterion: str = C.EXPECTED_VALUE_NAME
    sense: Sense
    value: float = Field(ge=0.0, allow_inf_nan=False)
    mc_se: float = Field(ge=0.0, allow_inf_nan=False)
    ess: float
    current_score: float = Field(allow_inf_nan=False)
    perfect_info_score: float = Field(allow_inf_nan=False)

    @field_validator("ess")
    @classmethod
    def _validate_ess(cls, v: float) -> float:
        if math.isnan(v):
            return v
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"ess must be finite and > 0 (or NaN), got {v}.")
        return v

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield build_evpi_renderable(self)

    def __str__(self) -> str:
        return render_plain(build_evpi_renderable(self))

    def _repr_html_(self) -> str:
        return format_evpi_html(self)


def evpi(
    payoffs: xr.DataArray,
    *,
    sample_dims: tuple[str, ...],
    sense: Sense = "maximise",
    criterion: Criterion | None = None,
) -> EVPIResult:
    """Compute Value of Perfect Information from canonical payoffs."""
    active: Criterion = ExpectedValue() if criterion is None else criterion
    if not (
        isinstance(active, CashInvariantCriterion) and active.is_cash_invariant is True
    ):
        raise TypeError(
            f"Criterion {active.name!r} is not cash-invariant; "
            "perfect-information value rho(max_a Y_a) - max_a rho(Y_a) is only "
            "well-defined in outcome units for cash-invariant criteria "
            "(such as ExpectedValue, CVaR, MeanCVaR, or CARA)."
        )

    stacked = stack_samples(payoffs, sample_dims)
    canonical_scores = active.score(stacked)
    if canonical_scores.dims != (C.ACTION_DIM,):
        raise ValueError(
            f"Criterion {active.name!r} returned dims {canonical_scores.dims!r}, "
            f"expected ({C.ACTION_DIM!r},)."
        )
    canon_vals = np.asarray(canonical_scores.values, dtype=np.float64)
    require_finite(canon_vals, f"Scores from {active.name!r}")

    best_idx = int(np.argmax(canon_vals))
    best_canon = float(canon_vals[best_idx])

    best_action_draws = payoffs.isel({C.ACTION_DIM: best_idx}, drop=True)
    best_per_draw = payoffs.max(dim=C.ACTION_DIM)
    paired_payoffs = xr.concat(
        [best_action_draws, best_per_draw],
        dim=xr.DataArray(
            ["current", "perfect_info"], dims=(C.ACTION_DIM,), name=C.ACTION_DIM
        ),
    ).transpose(*sample_dims, C.ACTION_DIM)

    paired_scores = active.score(stack_samples(paired_payoffs, sample_dims))
    perf_canon = float(paired_scores.isel({C.ACTION_DIM: 1}).values)
    require_finite(np.array([perf_canon]), f"Perfect-info score from {active.name!r}")

    raw_value = perf_canon - best_canon
    scale = max(1.0, abs(perf_canon), abs(best_canon))
    value = 0.0 if -1e-12 * scale <= raw_value < 0.0 else raw_value

    ess, mc_se = paired_diff_uncertainty(active, paired_payoffs, sample_dims)

    sign = 1.0 if sense == "maximise" else -1.0
    return EVPIResult(
        criterion=active.name,
        sense=sense,
        value=value,
        mc_se=mc_se,
        ess=ess,
        current_score=float(sign * best_canon),
        perfect_info_score=float(sign * perf_canon),
    )
