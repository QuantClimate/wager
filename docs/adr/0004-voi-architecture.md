# ADR-0004: Value of Information architecture and seams

- **Status:** Accepted

## Context

`wager` aims to provide the complete Value of Information (VoI) triad — perfect information (EVPI), partial perfect information (EVPPI), and sample information (EVSI / ENBS) — without coupling to probabilistic programming frameworks or machine-learning libraries, and without sacrificing honest Monte Carlo uncertainty quantification. Three design questions carry long-term API consequences: how to generalise perfect information to risk-averse criteria, how to estimate conditional expectations without adding heavy dependencies or upward bias, and how to handle near-zero cross-fitted VoI estimates.

## Decision

1. **Generalise `Decision.evpi(criterion=None)` behind `CashInvariantCriterion`.** Rather than introducing a second method name (`vopi`), extend `Decision.evpi` to accept any criterion implementing the runtime-checkable `CashInvariantCriterion` protocol (`ExpectedValue`, `CVaR`, `MeanCVaR`, `CARA`), where $\rho(\max_a Y_a) - \max_a \rho(Y_a)$ is an exact willingness to pay in outcome units. Reject non-cash-invariant criteria (such as `ThresholdProbability` or unverified callables) explicitly with `TypeError`.
2. **Pluggable `Smoother` protocol with a pure-SciPy `PenalisedSpline` default.** Both EVPPI and regression EVSI reduce to estimating $\mathbb{E}[Y_a \mid X]$. Define a minimal runtime-checkable `Smoother` protocol (`name`, `fit_predict(x_train, y_train, x_test)`) mirroring `Criterion`, with a single pure-NumPy/SciPy penalised spline default selected via generalised cross-validation.
3. **Chain-aware cross-fitting and unclamped estimates for EVPPI and EVSI.** Evaluate induced decision rules out-of-fold (splitting by MCMC chain when multiple chains are present, or contiguous folds on flat draws) against realised payoffs to eliminate upward Jensen overfitting bias and yield exact per-draw paired gains for split-chain ESS and MCSE. Leave cross-fitted EVPPI and EVSI estimates unclamped so estimates remain statistically unbiased alongside their MCSE; enforce non-negativity only on exact EVPI.
4. **Scope EVPPI and EVSI to `ExpectedValue` initially.** Regression VoI estimators (Strong, Oakley & Brennan 2014, 2015) rely on the optimal information-conditioned policy being $\arg\max_a \mathbb{E}[Y_a \mid X]$, which does not hold for non-linear tail risk measures such as `CVaR`. Defer risk-aware partial and sample information until sound estimators are established.

## Consequences

- `wager` remains zero-dependency beyond its existing scientific stack (`numpy`, `scipy`, `xarray`, `arviz-stats`, `arch`), while users can plug in any external regressor via `Smoother`.
- Cross-fitted EVPPI and EVSI estimates may be slightly negative when a parameter or study carries negligible information; this is intentional and signals noise or smoother misspecification rather than masking it with an upward-biased zero floor.
- `EVPIResult` reports `criterion`, `current_score`, and `perfect_info_score` rather than `expected_current` and `expected_perfect_info`, matching `DecisionResult` across all cash-invariant criteria.
