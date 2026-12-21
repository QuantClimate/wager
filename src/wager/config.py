"""Centralised library-wide constants for wager.

Import internally as::

    from wager.config import Constants as C
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class _Constants:
    """Immutable namespace of canonical dimension names and defaults."""

    # --- Canonical xarray dimensions (`_dims.py`, `beliefs.py`, `decision.py`) ---
    SAMPLE_DIM: str = "sample"
    CHAIN_DIM: str = "chain"
    DRAW_DIM: str = "draw"
    ACTION_DIM: str = "action"
    CRITERION_DIM: str = "criterion"
    MCMC_DIMS: tuple[str, str] = (CHAIN_DIM, DRAW_DIM)

    # --- Ingestion defaults (`beliefs.py`) ---
    DEFAULT_GROUP: str = "posterior"
    DEFAULT_DATAARRAY_VAR: str = "value"

    # --- Criterion defaults (`criteria.py`) ---
    DEFAULT_CVAR_ALPHA: float = 0.05
    DEFAULT_RISK_WEIGHT: float = 0.5
    DEFAULT_CRITERION_NAME: str = "custom"
    EXPECTED_VALUE_NAME: str = "expected_value"

    # --- Uncertainty estimation (`_uncertainty.py`) ---
    DEFAULT_N_BOOT: int = 200
    DEFAULT_BOOT_SEED: int = 0

    # --- Display & diagnostics (`_display.py`) ---
    MIN_ESS_WARNING: float = 400.0
    MARGIN_Z_WARNING: float = 2.0
    DEFAULT_PLAIN_WIDTH: int = 100
    MAX_PLAIN_WIDTH: int = 10_000
    ACCENT_COLOR: str = "#7a2e2a"
    WARNING_COLOR: str = "#9a7020"


Constants: Final[_Constants] = _Constants()
