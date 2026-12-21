"""Chain-aware Monte Carlo uncertainty via arviz-stats and arch.bootstrap."""

from __future__ import annotations

import numpy as np
import xarray as xr
from arch.bootstrap import CircularBlockBootstrap, IIDBootstrap
from arviz_stats.base import array_stats

from wager._dims import stack_samples
from wager.config import Constants as C
from wager.criteria import Criterion, DifferentiableCriterion


def split_ess_and_mcse(values: np.ndarray) -> tuple[float, float]:
    """Compute effective sample size and MCSE for 1D (i.i.d.) or 2D (chain, draw)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        n = arr.shape[0]
        if n <= 1:
            return float(n), 0.0
        sd = float(np.std(arr, ddof=1))
        return float(n), (sd / np.sqrt(n) if sd > 0.0 else 0.0)

    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")

    ess = float(array_stats.ess(arr, method="mean"))
    mc_se = float(array_stats.mcse(arr, method="mean"))
    return ess, mc_se


def _bootstrap_uncertainty(
    criterion: Criterion,
    payoffs: xr.DataArray,
    sample_dims: tuple[str, ...],
    best_idx: int,
    n_boot: int = C.DEFAULT_N_BOOT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic paired bootstrap fallback via ``arch.bootstrap``."""
    action_coord = payoffs.coords[C.ACTION_DIM]
    if sample_dims == C.MCMC_DIMS:
        arr = np.asarray(
            payoffs.transpose(*C.MCMC_DIMS, C.ACTION_DIM).values, dtype=np.float64
        )
        n_chains, n_draws, n_actions = arr.shape
        block = max(1, round(n_draws ** (1.0 / 3.0)))
        chain_iters = [
            CircularBlockBootstrap(
                block, arr[c], seed=C.DEFAULT_BOOT_SEED + c
            ).bootstrap(n_boot)
            for c in range(n_chains)
        ]
        replicates = (
            np.concatenate([pos[0] for pos, _ in draws], axis=0)
            for draws in zip(*chain_iters, strict=True)
        )
    else:
        arr = np.asarray(
            payoffs.transpose(C.SAMPLE_DIM, C.ACTION_DIM).values, dtype=np.float64
        )
        n_actions = arr.shape[1]
        bs = IIDBootstrap(arr, seed=C.DEFAULT_BOOT_SEED)
        replicates = (pos[0] for pos, _ in bs.bootstrap(n_boot))

    boot_scores = np.empty((n_boot, n_actions), dtype=np.float64)
    for b, sampled in enumerate(replicates):
        da = xr.DataArray(
            sampled,
            dims=(C.SAMPLE_DIM, C.ACTION_DIM),
            coords={C.ACTION_DIM: action_coord},
        )
        boot_scores[b] = np.asarray(criterion.score(da).values, dtype=np.float64)

    mc_se = np.std(boot_scores, axis=0, ddof=1)
    diffs = boot_scores - boot_scores[:, [best_idx]]
    diff_se = np.std(diffs, axis=0, ddof=1)
    diff_se[best_idx] = 0.0
    ess = np.full(n_actions, np.nan, dtype=np.float64)
    return mc_se, diff_se, ess


def criterion_uncertainty(
    criterion: Criterion,
    payoffs: xr.DataArray,
    sample_dims: tuple[str, ...],
    best_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(mc_se, diff_se, ess)`` per action for ``criterion``."""
    if not isinstance(criterion, DifferentiableCriterion):
        return _bootstrap_uncertainty(criterion, payoffs, sample_dims, best_idx)

    stacked = stack_samples(payoffs, sample_dims)
    psi_da = criterion.influence(stacked)
    psi = np.asarray(
        psi_da.transpose(C.SAMPLE_DIM, C.ACTION_DIM).values, dtype=np.float64
    )

    sample_shape = tuple(payoffs.sizes[d] for d in sample_dims)
    n_actions = psi.shape[1]
    psi_shaped = psi.reshape(*sample_shape, n_actions)
    best_psi = psi_shaped[..., best_idx]

    mc_se = np.empty(n_actions, dtype=np.float64)
    diff_se = np.empty(n_actions, dtype=np.float64)
    ess = np.empty(n_actions, dtype=np.float64)

    for j in range(n_actions):
        ess[j], mc_se[j] = split_ess_and_mcse(psi_shaped[..., j])
        if j == best_idx:
            diff_se[j] = 0.0
        else:
            _, diff_se[j] = split_ess_and_mcse(psi_shaped[..., j] - best_psi)

    return mc_se, diff_se, ess


def paired_diff_uncertainty(
    criterion: Criterion,
    paired_payoffs: xr.DataArray,
    sample_dims: tuple[str, ...],
) -> tuple[float, float]:
    """Return ``(ess, mc_se)`` for ``rho(col 1) - rho(col 0)`` under CRN."""
    if not isinstance(criterion, DifferentiableCriterion):
        _, diff_se, _ = _bootstrap_uncertainty(
            criterion, paired_payoffs, sample_dims, best_idx=0
        )
        return float("nan"), float(diff_se[1])

    stacked = stack_samples(paired_payoffs, sample_dims)
    psi_da = criterion.influence(stacked)
    psi = np.asarray(
        psi_da.transpose(C.SAMPLE_DIM, C.ACTION_DIM).values, dtype=np.float64
    )
    sample_shape = tuple(paired_payoffs.sizes[d] for d in sample_dims)
    psi_diff = (psi[:, 1] - psi[:, 0]).reshape(sample_shape)
    return split_ess_and_mcse(psi_diff)
