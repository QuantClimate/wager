"""Value of Information estimators."""

from __future__ import annotations

import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console, ConsoleOptions, RenderResult

from wager._dims import stack_samples
from wager._display import build_evpi_renderable, format_evpi_html, render_plain
from wager._uncertainty import split_ess_and_mcse
from wager.config import Constants as C
from wager.types import Sense


class EVPIResult(BaseModel):
    """Expected Value of Perfect Information estimate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sense: Sense
    value: float = Field(ge=0.0, allow_inf_nan=False)
    mc_se: float = Field(ge=0.0, allow_inf_nan=False)
    ess: float = Field(gt=0.0, allow_inf_nan=False)
    expected_current: float = Field(allow_inf_nan=False)
    expected_perfect_info: float = Field(allow_inf_nan=False)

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
) -> EVPIResult:
    """Compute Expected Value of Perfect Information from canonical payoffs."""
    stacked = stack_samples(payoffs, sample_dims)
    data = np.asarray(
        stacked.transpose(C.SAMPLE_DIM, C.ACTION_DIM).values, dtype=np.float64
    )

    best_per_draw = np.max(data, axis=1)
    expected_by_action = np.mean(data, axis=0)
    best_idx = int(np.argmax(expected_by_action))

    regret_of_best = best_per_draw - data[:, best_idx]
    value = float(np.mean(regret_of_best))
    sample_shape = tuple(payoffs.sizes[d] for d in sample_dims)
    ess, mc_se = split_ess_and_mcse(regret_of_best.reshape(sample_shape))

    sign = 1.0 if sense == "maximise" else -1.0
    return EVPIResult(
        sense=sense,
        value=value,
        mc_se=mc_se,
        ess=ess,
        expected_current=float(sign * expected_by_action[best_idx]),
        expected_perfect_info=float(sign * np.mean(best_per_draw)),
    )
