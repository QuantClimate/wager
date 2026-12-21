"""Tests for Smoother protocol, PenalisedSpline, and cross-fitted VoI engine."""

from __future__ import annotations

import numpy as np
import pytest
from jaxtyping import TypeCheckError
from pydantic import ValidationError
from scipy.stats import norm

from wager import Decision, PenalisedSpline, Smoother
from wager.voi import cross_fitted_voi


def _normal_linear_voi(mean: float, sd: float) -> float:
    """Exact E[max(W, 0)] - max(E[W], 0) for W ~ Normal(mean, sd^2)."""
    z = mean / sd
    perfect = mean * float(norm.cdf(z)) + sd * float(norm.pdf(z))
    return perfect - max(mean, 0.0)


def _ar1_chains(
    rng: np.random.Generator,
    *,
    n_chains: int = 4,
    n_draws: int = 300,
    phi: float = 0.8,
) -> np.ndarray:
    x = np.zeros((n_chains, n_draws), dtype=np.float64)
    scale = np.sqrt(1.0 - phi**2)
    for t in range(1, n_draws):
        x[:, t] = phi * x[:, t - 1] + rng.normal(0.0, scale, size=n_chains)
    return x


def test_smoother_protocol_and_validation() -> None:
    spline = PenalisedSpline()
    assert isinstance(spline, Smoother)
    assert spline.name == "penalised_spline(k=10)"
    assert PenalisedSpline(n_basis=8, degree=2).name == "penalised_spline(k=8, d=2)"

    with pytest.raises(ValidationError):
        PenalisedSpline(n_basis=3)
    with pytest.raises(ValidationError):
        PenalisedSpline(degree=6)
    with pytest.raises(ValidationError, match="exceed degree"):
        PenalisedSpline(n_basis=4, degree=4)
    with pytest.raises(ValidationError):
        PenalisedSpline(unknown=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        spline.n_basis = 12

    x = np.linspace(0.0, 1.0, 20)[:, np.newaxis]
    y = np.column_stack([x[:, 0], np.ones(20)])
    with pytest.raises(TypeCheckError):
        spline.fit_predict(x[:, 0], y, x)
    with pytest.raises(TypeCheckError):
        spline.fit_predict(x, y[:, 0], x)
    with pytest.raises(TypeCheckError):
        spline.fit_predict(x, y[:10], x)
    with pytest.raises(TypeCheckError):
        spline.fit_predict(x, y, np.ones((5, 2)))
    with pytest.raises(ValueError, match="at least 2 rows"):
        spline.fit_predict(x[:1], y[:1], x)
    with pytest.raises(ValueError, match="non-empty"):
        spline.fit_predict(x, y, np.empty((0, 1)))
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        spline.fit_predict(bad, y, x)

    # Integer arrays satisfy Real[np.ndarray, ...] and return float64 predictions
    int_x = np.array([[0], [1], [0], [1]], dtype=np.int64)
    int_y = np.array([[10], [20], [10], [20]], dtype=np.int64)
    int_pred = spline.fit_predict(int_x, int_y, np.array([[0], [1]], dtype=np.int64))
    assert int_pred.dtype == np.float64
    np.testing.assert_allclose(int_pred[:, 0], [10.0, 20.0], atol=1e-4)


def test_penalised_spline_nonlinear_constant_discrete_and_extrapolation() -> None:
    rng = np.random.default_rng(7)
    x_train = rng.uniform(-2.0, 2.0, size=(600, 1))
    y_train = np.column_stack(
        [
            np.sin(2.0 * x_train[:, 0]) + rng.normal(0.0, 0.15, size=600),
            np.full(600, 5.0),
        ]
    )
    # Include out-of-range test points beyond [-2, 2] to test clamping safety
    x_test = np.linspace(-3.0, 3.0, 200)[:, np.newaxis]
    preds = PenalisedSpline().fit_predict(x_train, y_train, x_test)
    assert preds.shape == (200, 2)
    assert np.all(np.isfinite(preds))
    np.testing.assert_allclose(preds[:, 1], 5.0, atol=1e-10)

    inside = (x_test[:, 0] >= -1.8) & (x_test[:, 0] <= 1.8)
    truth = np.sin(2.0 * x_test[inside, 0])
    r2 = 1.0 - np.sum((truth - preds[inside, 0]) ** 2) / np.sum(
        (truth - truth.mean()) ** 2
    )
    assert r2 > 0.97

    # All-constant predictors return training mean
    const_x = np.ones((20, 2))
    const_pred = PenalisedSpline().fit_predict(const_x, y_train[:20], np.ones((5, 2)))
    np.testing.assert_allclose(const_pred, np.tile(y_train[:20].mean(axis=0), (5, 1)))

    # Binary predictor + constant predictor mixed
    b_train = rng.integers(0, 2, size=400).astype(np.float64)
    y_bin = (3.0 + 4.0 * b_train)[:, np.newaxis]
    x_mix_tr = np.column_stack([b_train, np.ones(400)])
    x_mix_te = np.array([[0.0, 1.0], [1.0, 1.0]])
    bin_pred = PenalisedSpline().fit_predict(x_mix_tr, y_bin, x_mix_te)
    np.testing.assert_allclose(bin_pred[:, 0], [3.0, 7.0], atol=1e-4)

    # Wide design matrix (n_params > n_train) solves cleanly via Cholesky + ridge
    small_x = rng.normal(size=(8, 2))
    small_y = rng.normal(size=(8, 2))
    wide_pred = PenalisedSpline(n_basis=10).fit_predict(small_x, small_y, small_x[:3])
    assert wide_pred.shape == (3, 2)
    assert np.all(np.isfinite(wide_pred))


def test_penalised_spline_interactions_and_high_dim_additive() -> None:
    rng = np.random.default_rng(13)
    x_tr = rng.normal(size=(1000, 2))
    x_te = rng.normal(size=(300, 2))
    y_tr = (x_tr[:, 0] * x_tr[:, 1])[:, np.newaxis]
    y_te = x_te[:, 0] * x_te[:, 1]

    # Bilinear interaction captured accurately with interactions=True
    pred_inter = PenalisedSpline(interactions=True).fit_predict(x_tr, y_tr, x_te)[:, 0]
    r2_inter = 1.0 - np.sum((y_te - pred_inter) ** 2) / np.sum(
        (y_te - y_te.mean()) ** 2
    )
    assert r2_inter > 0.98

    # Additive model with interactions=False
    y_add_tr = (np.sin(x_tr[:, 0]) + 0.5 * x_tr[:, 1] ** 2)[:, np.newaxis]
    y_add_te = np.sin(x_te[:, 0]) + 0.5 * x_te[:, 1] ** 2
    pred_add = PenalisedSpline(interactions=False).fit_predict(x_tr, y_add_tr, x_te)[
        :, 0
    ]
    r2_add = 1.0 - np.sum((y_add_te - pred_add) ** 2) / np.sum(
        (y_add_te - y_add_te.mean()) ** 2
    )
    assert r2_add > 0.92

    # High-dimensional (> MAX_INTERACTION_DIM) skips interactions and stays accurate
    x_hi_tr = rng.normal(size=(800, 8))
    x_hi_te = rng.normal(size=(200, 8))
    y_hi_tr = (2.0 * x_hi_tr[:, 0] - x_hi_tr[:, 3])[:, np.newaxis]
    y_hi_te = 2.0 * x_hi_te[:, 0] - x_hi_te[:, 3]
    pred_hi = PenalisedSpline(interactions=True).fit_predict(x_hi_tr, y_hi_tr, x_hi_te)[
        :, 0
    ]
    r2_hi = 1.0 - np.sum((y_hi_te - pred_hi) ** 2) / np.sum(
        (y_hi_te - y_hi_te.mean()) ** 2
    )
    assert r2_hi > 0.95


def test_cross_fitted_voi_matches_closed_form_normal_oracle() -> None:
    rng = np.random.default_rng(101)
    n_samples = 4000
    mu1, sd1 = 0.4, 2.0
    mu2, sd2 = 0.0, 1.5
    theta1 = rng.normal(mu1, sd1, size=n_samples)
    theta2 = rng.normal(mu2, sd2, size=n_samples)

    payoff_dec = Decision.from_payoffs(
        {"status_quo": np.zeros(n_samples), "act": theta1 + theta2}
    )
    est = cross_fitted_voi(
        payoff_dec.payoffs,
        theta1,
        sample_dims=payoff_dec.sample_dims,
        sense=payoff_dec.sense,
    )
    exact_evppi = _normal_linear_voi(mu1 + mu2, sd1)
    assert est.smoother == "penalised_spline(k=10)"
    assert est.n_folds == 5
    assert abs(est.value - exact_evppi) < max(3.0 * est.mc_se, 0.05)
    assert np.isclose(est.info_score - est.current_score, est.value)
    assert np.isnan(float(est.r_squared.sel(action="status_quo")))
    expected_r2 = sd1**2 / (sd1**2 + sd2**2)
    assert abs(float(est.r_squared.sel(action="act")) - expected_r2) < 0.05

    # Loss framing reports positive VoI with info_score < current_score
    loss_dec = Decision.from_losses(
        {"status_quo": np.full(n_samples, 10.0), "act": 10.0 - (theta1 + theta2)}
    )
    est_loss = cross_fitted_voi(
        loss_dec.payoffs,
        theta1[:, np.newaxis],
        sample_dims=loss_dec.sample_dims,
        sense=loss_dec.sense,
    )
    assert np.isclose(est_loss.value, est.value, atol=1e-12)
    assert est_loss.info_score < est_loss.current_score
    assert np.isclose(est_loss.current_score - est_loss.info_score, est_loss.value)


def test_cross_fitted_voi_matches_bilinear_interaction_oracle() -> None:
    rng = np.random.default_rng(202)
    n_samples = 4000
    t1 = rng.normal(size=n_samples)
    t2 = rng.normal(size=n_samples)
    dec = Decision.from_payoffs({"zero": np.zeros(n_samples), "prod": t1 * t2})

    est = cross_fitted_voi(
        dec.payoffs,
        np.column_stack([t1, t2]),
        sample_dims=dec.sample_dims,
    )
    exact = 1.0 / np.pi
    assert abs(est.value - exact) < max(3.0 * est.mc_se, 0.03)
    assert float(est.r_squared.sel(action="prod")) > 0.95


def test_cross_fitted_voi_pure_noise_has_no_upward_bias() -> None:
    rng = np.random.default_rng(303)
    n_samples = 2000
    noise_x = rng.normal(size=(n_samples, 2))
    # Strictly better action: pure noise should never inflate VoI upward
    dec_sep = Decision.from_payoffs(
        {
            "weak": rng.normal(0.0, 2.0, size=n_samples),
            "strong": rng.normal(0.5, 2.0, size=n_samples),
        }
    )
    est_sep = cross_fitted_voi(
        dec_sep.payoffs, noise_x, sample_dims=dec_sep.sample_dims
    )
    assert est_sep.value <= 3.0 * max(est_sep.mc_se, 1e-3)

    # Equal-mean noisy actions: estimate stays centred at 0 (unclamped)
    dec_eq = Decision.from_payoffs(
        {
            "a": rng.normal(0.0, 1.0, size=n_samples),
            "b": rng.normal(0.0, 1.0, size=n_samples),
        }
    )
    est_eq = cross_fitted_voi(dec_eq.payoffs, noise_x, sample_dims=dec_eq.sample_dims)
    assert abs(est_eq.value) < 3.0 * max(est_eq.mc_se, 1e-3)


def test_cross_fitted_voi_chain_aware_mcmc_and_single_chain_fallback() -> None:
    rng = np.random.default_rng(404)
    z = _ar1_chains(rng, n_chains=4, n_draws=300, phi=0.8)
    dec = Decision.from_payoffs({"pos": z, "neg": -z})

    est = cross_fitted_voi(
        dec.payoffs,
        z.ravel()[:, np.newaxis],
        sample_dims=dec.sample_dims,
    )
    assert est.n_folds == 4  # Split by MCMC chain
    assert est.value > 0.5
    assert est.mc_se > 0.0
    assert est.ess < dec.n_samples

    # Single-chain (1, n_draws) falls back to contiguous block folds
    z1 = z[:1]
    dec1 = Decision.from_payoffs({"pos": z1, "neg": -z1})
    est1 = cross_fitted_voi(
        dec1.payoffs,
        z1.ravel()[:, np.newaxis],
        sample_dims=dec1.sample_dims,
        n_folds=4,
    )
    assert est1.n_folds == 4
    assert est1.value > 0.5


def test_cross_fitted_voi_custom_smoother_and_errors() -> None:
    class _LinearOLS:
        @property
        def name(self) -> str:
            return "ols"

        def fit_predict(
            self,
            x_train: np.ndarray,
            y_train: np.ndarray,
            x_test: np.ndarray,
        ) -> np.ndarray:
            x_tr = np.column_stack([np.ones(len(x_train)), x_train])
            x_te = np.column_stack([np.ones(len(x_test)), x_test])
            coef, *_ = np.linalg.lstsq(x_tr, y_train, rcond=None)
            return x_te @ coef

    rng = np.random.default_rng(505)
    x = rng.normal(size=1000)
    dec = Decision.from_payoffs({"zero": np.zeros(1000), "lin": 2.0 * x})
    est = cross_fitted_voi(
        dec.payoffs, x, sample_dims=dec.sample_dims, smoother=_LinearOLS()
    )
    assert est.smoother == "ols"
    assert abs(est.value - _normal_linear_voi(0.0, 2.0)) < 3.0 * est.mc_se

    with pytest.raises(TypeError, match="Smoother protocol"):
        cross_fitted_voi(
            dec.payoffs,
            x,
            sample_dims=dec.sample_dims,
            smoother="bad",  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(ValueError, match="predictors must have shape"):
        cross_fitted_voi(dec.payoffs, x[:10], sample_dims=dec.sample_dims)

    with pytest.raises(ValueError, match="n_folds"):
        cross_fitted_voi(dec.payoffs, x, sample_dims=dec.sample_dims, n_folds=1)

    tiny = Decision.from_payoffs({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]})
    with pytest.raises(ValueError, match="at least 4 samples"):
        cross_fitted_voi(
            tiny.payoffs, np.array([1.0, 2.0, 3.0]), sample_dims=tiny.sample_dims
        )

    class _BadShapeSmoother:
        @property
        def name(self) -> str:
            return "bad_shape"

        def fit_predict(
            self,
            x_train: np.ndarray,
            y_train: np.ndarray,
            x_test: np.ndarray,
        ) -> np.ndarray:
            return np.zeros((len(x_test), 1))

    with pytest.raises(ValueError, match="returned shape"):
        cross_fitted_voi(
            dec.payoffs,
            x,
            sample_dims=dec.sample_dims,
            smoother=_BadShapeSmoother(),
        )
