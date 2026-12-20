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

    # --- Uncertainty estimation (`_uncertainty.py`) ---
    DEFAULT_N_BOOT: int = 200
    DEFAULT_BOOT_SEED: int = 0


Constants: Final[_Constants] = _Constants()
