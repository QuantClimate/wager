"""Smoother protocol and pure-SciPy penalised B-spline conditional-expectation model."""

from __future__ import annotations

from typing import Protocol, Self, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve

from wager._dims import require_finite
from wager.config import Constants as C

_SPEC_CONFIG = ConfigDict(frozen=True, extra="forbid")


@runtime_checkable
class Smoother(Protocol):
    """Conditional-expectation estimator predicting ``E[Y | X]`` for all actions.

    Implementations fit on training predictors ``x_train`` of shape
    ``(n_train, n_features)`` and multi-output canonical payoffs ``y_train`` of
    shape ``(n_train, n_actions)``, returning predicted conditional expectations
    for ``x_test`` of shape ``(n_test, n_actions)``.
    """

    @property
    def name(self) -> str:
        """Human-readable identifier for this smoother."""
        ...

    def fit_predict(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
    ) -> np.ndarray:
        """Fit on ``(x_train, y_train)`` and predict ``E[Y | X]`` at ``x_test``."""
        ...


def _validate_smoother_inputs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    x_te = np.asarray(x_test, dtype=np.float64)

    if x_tr.ndim != 2 or x_te.ndim != 2:
        raise ValueError(
            "x_train and x_test must be 2D arrays with shape (n_samples, n_features); "
            f"got {x_tr.shape} and {x_te.shape}."
        )
    if y_tr.ndim != 2:
        raise ValueError(
            f"y_train must be a 2D array with shape (n_samples, n_actions); "
            f"got {y_tr.shape}."
        )
    if x_tr.shape[0] != y_tr.shape[0]:
        raise ValueError(
            f"x_train ({x_tr.shape[0]}) and y_train ({y_tr.shape[0]}) must have the "
            "same number of rows."
        )
    if x_tr.shape[1] != x_te.shape[1]:
        raise ValueError(
            f"x_train ({x_tr.shape[1]}) and x_test ({x_te.shape[1]}) must have the "
            "same number of features."
        )
    if x_tr.shape[0] < 2:
        raise ValueError(f"x_train requires at least 2 rows, got {x_tr.shape[0]}.")
    if x_tr.shape[1] == 0 or y_tr.shape[1] == 0 or x_te.shape[0] == 0:
        raise ValueError("Smoother inputs must be non-empty.")

    require_finite(x_tr, "x_train")
    require_finite(y_tr, "y_train")
    require_finite(x_te, "x_test")
    return x_tr, y_tr, x_te


def _column_spline_block(
    col_train: np.ndarray,
    col_test: np.ndarray,
    *,
    n_basis: int,
    degree: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build centred B-spline basis ``(train, test, penalty)`` for one predictor."""
    unique_vals = np.unique(col_train)
    n_unique = int(unique_vals.size)
    if n_unique < 2:
        return None

    k = min(n_basis, n_unique)
    d = min(degree, k - 1)
    lo = float(unique_vals[0])
    hi = float(unique_vals[-1])

    n_interior = max(0, k - d - 1)
    if n_interior > 0:
        probs = np.linspace(0.0, 1.0, n_interior + 2)[1:-1]
        interior = np.unique(np.quantile(unique_vals, probs))
        interior = interior[(interior > lo) & (interior < hi)]
    else:
        interior = np.empty(0, dtype=np.float64)

    knots = np.concatenate([np.full(d + 1, lo), interior, np.full(d + 1, hi)]).astype(
        np.float64
    )
    raw_train = BSpline.design_matrix(col_train, knots, d).toarray()
    # Clamp out-of-range test draws to training boundary to prevent tail blow-up
    clipped_test = np.clip(col_test, lo, hi)
    raw_test = BSpline.design_matrix(clipped_test, knots, d).toarray()

    n_cols = raw_train.shape[1]
    col_means = raw_train.mean(axis=0, keepdims=True)
    # Sum-to-zero identifiability constraint orthogonal to the constant column
    q_null, _ = np.linalg.qr(col_means.T, mode="complete")
    z_mat = q_null[:, 1:]

    b_train = raw_train @ z_mat
    b_test = raw_test @ z_mat

    if n_cols >= 3:
        diff = np.diff(np.eye(n_cols), n=2, axis=0)
    else:
        diff = np.diff(np.eye(n_cols), n=1, axis=0)
    raw_pen = diff.T @ diff
    pen = z_mat.T @ raw_pen @ z_mat

    # Normalise penalty scale to match the basis Gram matrix for shared lambda grids
    gram_norm = float(np.linalg.norm(b_train.T @ b_train, ord="fro"))
    pen_norm = float(np.linalg.norm(pen, ord="fro"))
    if pen_norm > 0.0 and gram_norm > 0.0:
        pen = pen * (gram_norm / pen_norm)

    return b_train, b_test, pen


def _pairwise_interaction_blocks(
    x_train: np.ndarray,
    x_test: np.ndarray,
    active_cols: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build centred, penalised pairwise product terms for low-D predictors."""
    n_active = len(active_cols)
    if n_active < 2 or n_active > C.MAX_INTERACTION_DIM:
        return None

    z_train_cols: list[np.ndarray] = []
    z_test_cols: list[np.ndarray] = []
    for j in active_cols:
        col_tr = x_train[:, j]
        lo, hi = float(np.min(col_tr)), float(np.max(col_tr))
        mean = float(np.mean(col_tr))
        sd = float(np.std(col_tr))
        scale = sd if sd > 0.0 else 1.0
        z_train_cols.append((col_tr - mean) / scale)
        z_test_cols.append((np.clip(x_test[:, j], lo, hi) - mean) / scale)

    inter_tr: list[np.ndarray] = []
    inter_te: list[np.ndarray] = []
    for i in range(n_active):
        for j in range(i + 1, n_active):
            prod_tr = z_train_cols[i] * z_train_cols[j]
            prod_te = z_test_cols[i] * z_test_cols[j]
            mu = float(np.mean(prod_tr))
            inter_tr.append(prod_tr - mu)
            inter_te.append(prod_te - mu)

    b_train = np.column_stack(inter_tr)
    b_test = np.column_stack(inter_te)
    pen = np.eye(b_train.shape[1], dtype=np.float64)
    gram_norm = float(np.linalg.norm(b_train.T @ b_train, ord="fro"))
    pen_norm = float(np.linalg.norm(pen, ord="fro"))
    if pen_norm > 0.0 and gram_norm > 0.0:
        pen = pen * (gram_norm / pen_norm)
    return b_train, b_test, pen


def _solve_gcv_penalised(
    design_train: np.ndarray,
    design_test: np.ndarray,
    penalty: np.ndarray,
    y_train: np.ndarray,
) -> np.ndarray:
    """Solve penalised least squares with per-action GCV smoothing selection."""
    n_train, n_params = design_train.shape
    n_actions = y_train.shape[1]

    q_mat, r_mat = np.linalg.qr(design_train, mode="reduced")
    r_gram = r_mat.T @ r_mat
    z_y = q_mat.T @ y_train
    rty = r_mat.T @ z_y

    total_sq = np.sum(y_train * y_train, axis=0)
    proj_sq = np.sum(z_y * z_y, axis=0)
    orth_rss = np.maximum(total_sq - proj_sq, 0.0)

    # Search from largest (smoothest) to smallest lambda so ties favour smoothness
    lambdas = np.geomspace(1e6, 1e-6, C.DEFAULT_GCV_GRID_SIZE)
    eye = np.eye(n_params, dtype=np.float64)
    r_t = r_mat.T

    best_gcv = np.full(n_actions, np.inf, dtype=np.float64)
    best_beta = np.zeros((n_params, n_actions), dtype=np.float64)
    best_beta[0, :] = np.mean(y_train, axis=0)

    for lam in lambdas:
        system = r_gram + lam * penalty + C.SPLINE_RIDGE_EPS * eye
        try:
            cho = cho_factor(system, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            continue

        beta = cho_solve(cho, rty, check_finite=False)
        # edf = tr(X H^{-1} X^T) = tr(R H^{-1} R^T)
        h_inv_rt = cho_solve(cho, r_t, check_finite=False)
        edf = float(np.sum(r_t * h_inv_rt))
        denom = 1.0 - edf / n_train
        if denom <= 1e-6:
            continue

        resid_in_col = r_mat @ beta - z_y
        rss = orth_rss + np.sum(resid_in_col * resid_in_col, axis=0)
        gcv = (rss / n_train) / (denom * denom)

        improved = gcv < best_gcv
        if np.any(improved):
            best_gcv[improved] = gcv[improved]
            best_beta[:, improved] = beta[:, improved]

    return design_test @ best_beta


class PenalisedSpline(BaseModel):
    """Pure-SciPy additive penalised B-spline smoother with GCV tuning.

    Uses cubic (by default) B-spline bases with second-difference roughness
    penalties and per-action Generalised Cross-Validation (GCV) smoothing
    selection. When ``interactions=True`` and the number of non-constant
    predictors is between 2 and ``6``, adds centred penalised pairwise product
    terms to capture bilinear interactions.
    """

    model_config = _SPEC_CONFIG

    n_basis: int = Field(default=C.DEFAULT_SPLINE_BASIS, ge=4, le=100)
    degree: int = Field(default=C.DEFAULT_SPLINE_DEGREE, ge=1, le=5)
    interactions: bool = True

    @model_validator(mode="after")
    def _check_basis_degree(self) -> Self:
        if self.n_basis <= self.degree:
            raise ValueError(
                f"n_basis ({self.n_basis}) must exceed degree ({self.degree})."
            )
        return self

    @property
    def name(self) -> str:
        if self.degree == C.DEFAULT_SPLINE_DEGREE:
            return f"penalised_spline(k={self.n_basis})"
        return f"penalised_spline(k={self.n_basis}, d={self.degree})"

    def fit_predict(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
    ) -> np.ndarray:
        """Fit additive penalised splines on ``(x_train, y_train)`` for ``x_test``."""
        x_tr, y_tr, x_te = _validate_smoother_inputs(x_train, y_train, x_test)
        n_train, n_features = x_tr.shape
        n_test = x_te.shape[0]

        train_blocks: list[np.ndarray] = [np.ones((n_train, 1), dtype=np.float64)]
        test_blocks: list[np.ndarray] = [np.ones((n_test, 1), dtype=np.float64)]
        pen_blocks: list[np.ndarray] = [np.zeros((1, 1), dtype=np.float64)]
        active_cols: list[int] = []

        for j in range(n_features):
            block = _column_spline_block(
                x_tr[:, j],
                x_te[:, j],
                n_basis=self.n_basis,
                degree=self.degree,
            )
            if block is None:
                continue
            b_tr, b_te, pen = block
            train_blocks.append(b_tr)
            test_blocks.append(b_te)
            pen_blocks.append(pen)
            active_cols.append(j)

        if not active_cols:
            return np.broadcast_to(
                y_tr.mean(axis=0, keepdims=True), (n_test, y_tr.shape[1])
            ).copy()

        if self.interactions:
            inter = _pairwise_interaction_blocks(x_tr, x_te, active_cols)
            if inter is not None:
                b_tr, b_te, pen = inter
                train_blocks.append(b_tr)
                test_blocks.append(b_te)
                pen_blocks.append(pen)

        design_train = np.hstack(train_blocks)
        design_test = np.hstack(test_blocks)

        total_params = design_train.shape[1]
        penalty = np.zeros((total_params, total_params), dtype=np.float64)
        offset = 0
        for p_blk in pen_blocks:
            size = p_blk.shape[0]
            penalty[offset : offset + size, offset : offset + size] = p_blk
            offset += size

        return _solve_gcv_penalised(design_train, design_test, penalty, y_tr)
