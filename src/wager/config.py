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

    # --- Canonical xarray dimensions (`_dims.py`, `beliefs.py`) ---
    SAMPLE_DIM: str = "sample"
    CHAIN_DIM: str = "chain"
    DRAW_DIM: str = "draw"
    MCMC_DIMS: tuple[str, str] = (CHAIN_DIM, DRAW_DIM)

    # --- Ingestion defaults (`beliefs.py`) ---
    DEFAULT_GROUP: str = "posterior"
    DEFAULT_DATAARRAY_VAR: str = "value"


Constants: Final[_Constants] = _Constants()
