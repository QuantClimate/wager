"""Smoother protocol and pure-SciPy penalised B-spline conditional-expectation model."""

from __future__ import annotations

from typing import Protocol, Self, runtime_checkable

import numpy as np
from beartype import beartype as typechecker
from jaxtyping import Float, Real, jaxtyped
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.interpolate import BSpline
from scipy.linalg import eigh, solve_triangular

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
        x_train: Real[np.ndarray, "n_train n_features"],
        y_train: Real[np.ndarray, "n_train n_actions"],
        x_test: Real[np.ndarray, "n_test n_features"],
    ) -> Float[np.ndarray, "n_test n_actions"]:
        """Fit on ``(x_train, y_train)`` and predict ``E[Y | X]`` at ``x_test``.

        Args:
            x_train: Training predictor matrix of shape
                ``(n_train, n_features)``.
            y_train: Training canonical payoff matrix of shape
                ``(n_train, n_actions)``.
            x_test: Held-out predictor matrix of shape
                ``(n_test, n_features)``.

        Returns:
            Predicted conditional expectations of shape ``(n_test, n_actions)``.
        """
        ...


def _prepare_smoother_inputs(
    x_train: Real[np.ndarray, "n_train n_features"],
    y_train: Real[np.ndarray, "n_train n_actions"],
    x_test: Real[np.ndarray, "n_test n_features"],
) -> tuple[
    Float[np.ndarray, "n_train n_features"],
    Float[np.ndarray, "n_train n_actions"],
    Float[np.ndarray, "n_test n_features"],
]:
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    x_te = np.asarray(x_test, dtype=np.float64)

    if x_tr.shape[0] < 2:
        raise ValueError(f"x_train requires at least 2 rows, got {x_tr.shape[0]}.")
    if x_tr.shape[1] == 0 or y_tr.shape[1] == 0 or x_te.shape[0] == 0:
        raise ValueError("Smoother inputs must be non-empty.")

    require_finite(x_tr, "x_train")
    require_finite(y_tr, "y_train")
    require_finite(x_te, "x_test")
    return x_tr, y_tr, x_te


def _column_spline_block(
    col_train: Float[np.ndarray, " n_train"],
    col_test: Float[np.ndarray, " n_test"],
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
    x_train: Float[np.ndarray, "n_train n_features"],
    x_test: Float[np.ndarray, "n_test n_features"],
    active_cols: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build centred, penalised pairwise product terms for low-D predictors."""
    n_active = len(active_cols)
    if n_active < 2 or n_active > C.MAX_INTERACTION_DIM:
        return None

    sub_tr = x_train[:, active_cols]
    sub_te = x_test[:, active_cols]
    lo = sub_tr.min(axis=0)
    hi = sub_tr.max(axis=0)
    mean = sub_tr.mean(axis=0)
    sd = sub_tr.std(axis=0)
    scale = np.where(sd > 0.0, sd, 1.0)

    z_tr = (sub_tr - mean) / scale
    z_te = (np.clip(sub_te, lo, hi) - mean) / scale

    i_idx, j_idx = np.triu_indices(n_active, k=1)
    prod_tr = z_tr[:, i_idx] * z_tr[:, j_idx]
    prod_te = z_te[:, i_idx] * z_te[:, j_idx]
    mu = prod_tr.mean(axis=0, keepdims=True)
    b_train = prod_tr - mu
    b_test = prod_te - mu

    pen = np.eye(b_train.shape[1], dtype=np.float64)
    gram_norm = float(np.linalg.norm(b_train.T @ b_train, ord="fro"))
    pen_norm = float(np.linalg.norm(pen, ord="fro"))
    if pen_norm > 0.0 and gram_norm > 0.0:
        pen = pen * (gram_norm / pen_norm)
    return b_train, b_test, pen


def _solve_gcv_penalised(
    design_train: Float[np.ndarray, "n_train n_params"],
    design_test: Float[np.ndarray, "n_test n_params"],
    penalty: Float[np.ndarray, "n_params n_params"],
    y_train: Float[np.ndarray, "n_train n_actions"],
) -> Float[np.ndarray, "n_test n_actions"]:
    """Solve penalised least squares via Demmler-Reinsch GCV broadcasting."""
    n_train, n_params = design_train.shape
    n_actions = y_train.shape[1]

    q_mat, r_mat = np.linalg.qr(design_train, mode="reduced")
    g_0 = r_mat.T @ r_mat + C.SPLINE_RIDGE_EPS * np.eye(n_params, dtype=np.float64)
    z_y = q_mat.T @ y_train

    total_sq = np.sum(y_train * y_train, axis=0)
    proj_sq = np.sum(z_y * z_y, axis=0)
    orth_rss = np.maximum(total_sq - proj_sq, 0.0)

    # Demmler-Reinsch simultaneous diagonalisation: W^T G_0 W = I, W^T S W = diag(d)
    l_chol = np.linalg.cholesky(g_0)
    tmp = solve_triangular(l_chol, penalty, lower=True, check_finite=False)
    s_tilde = solve_triangular(l_chol, tmp.T, lower=True, check_finite=False)
    s_tilde = 0.5 * (s_tilde + s_tilde.T)
    eigvals, u_mat = eigh(s_tilde, check_finite=False)
    d_vals = np.maximum(eigvals, 0.0)
    w_mat = solve_triangular(l_chol.T, u_mat, lower=False, check_finite=False)

    rw = r_mat @ w_mat
    b0 = rw.T @ z_y

    # Search descending lambdas so np.argmin breaks ties towards smoother fits
    lambdas = np.geomspace(1e6, 1e-6, C.DEFAULT_GCV_GRID_SIZE)
    shrink = 1.0 / (1.0 + lambdas[:, np.newaxis] * d_vals[np.newaxis, :])

    edf = shrink @ np.sum(rw * rw, axis=0)
    denom = 1.0 - edf / n_train
    valid = denom > 1e-6
    safe_denom = np.where(valid, denom, 1.0)

    # Fitted coordinates in Q-basis for all (lambda, r, action) in one broadcast
    scaled_b0 = shrink[:, :, np.newaxis] * b0[np.newaxis, :, :]
    fitted_z = np.matmul(rw[np.newaxis, :, :], scaled_b0)
    resid = fitted_z - z_y[np.newaxis, :, :]
    rss = orth_rss[np.newaxis, :] + np.sum(resid * resid, axis=1)
    gcv = np.where(
        valid[:, np.newaxis],
        (rss / n_train) / (safe_denom[:, np.newaxis] ** 2),
        np.inf,
    )

    best_g = np.argmin(gcv, axis=0)
    best_beta = w_mat @ (shrink[best_g].T * b0)

    invalid_actions = ~np.isfinite(gcv[best_g, np.arange(n_actions)])
    if np.any(invalid_actions):
        best_beta[:, invalid_actions] = 0.0
        best_beta[0, invalid_actions] = np.mean(y_train[:, invalid_actions], axis=0)

    return design_test @ best_beta


class PenalisedSpline(BaseModel):
    """Pure-SciPy additive penalised B-spline smoother with GCV tuning.

    Uses cubic B-spline bases by default with second-difference roughness
    penalties and per-action Generalised Cross-Validation smoothing selection
    via Demmler-Reinsch diagonalisation. When ``interactions=True`` and the
    number of non-constant predictors lies between 2 and 6, adds centred
    penalised pairwise product terms to capture bilinear interactions.

    Attributes:
        n_basis: Maximum number of B-spline basis functions per predictor,
            between 4 and 100. Defaults to 10.
        degree: B-spline polynomial degree between 1 and 5. Must be strictly
            less than ``n_basis``. Defaults to 3.
        interactions: Whether to include centred penalised pairwise product
            terms for low-dimensional predictor sets. Defaults to ``True``.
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
        """Human-readable identifier encoding basis size and spline degree."""
        if self.degree == C.DEFAULT_SPLINE_DEGREE:
            return f"penalised_spline(k={self.n_basis})"
        return f"penalised_spline(k={self.n_basis}, d={self.degree})"

    @jaxtyped(typechecker=typechecker)
    def fit_predict(
        self,
        x_train: Real[np.ndarray, "n_train n_features"],
        y_train: Real[np.ndarray, "n_train n_actions"],
        x_test: Real[np.ndarray, "n_test n_features"],
    ) -> Float[np.ndarray, "n_test n_actions"]:
        """Fit additive penalised splines on ``(x_train, y_train)`` for ``x_test``.

        Args:
            x_train: Training predictor matrix of shape
                ``(n_train, n_features)`` with at least 2 rows.
            y_train: Training canonical payoff matrix of shape
                ``(n_train, n_actions)``.
            x_test: Held-out predictor matrix of shape
                ``(n_test, n_features)``. Values outside the training range are
                clamped to the boundary knots to prevent tail blow-up.

        Returns:
            Float64 predicted conditional expectations of shape
            ``(n_test, n_actions)``.

        Raises:
            jaxtyping.TypeCheckError: If array ranks, dtypes, or matching
                dimensions do not satisfy the signature.
            ValueError: If fewer than 2 training rows are provided, any input
                axis is empty, or any value is non-finite.
        """
        x_tr, y_tr, x_te = _prepare_smoother_inputs(x_train, y_train, x_test)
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
