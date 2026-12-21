# wager

Framework-agnostic Bayesian decision analysis and Value of Information over posterior and posterior-predictive draws.

## Language

### Core Decision Problem

**Belief**:
An immutable collection of posterior or posterior-predictive parameter draws representing epistemic and aleatoric uncertainty over states of the world, preserving MCMC chain structure and domain coordinates.
_Avoid_: Trace, Posterior, Samples, InferenceData

**Action**:
A single discrete candidate choice available to the decision-maker.
_Avoid_: Strategy, Option, Arm, Policy (reserve Policy for an information-conditioned decision rule)

**Payoff**:
A real-valued outcome for which higher values are strictly preferred, used as the canonical internal orientation across criteria.
_Avoid_: Reward, Return, Utility (unless specifically referring to a utility function)

**Loss**:
A real-valued cost or damage for which lower values are strictly preferred, preserved in its native sign at the decision boundary.
_Avoid_: Cost (when referring generically to the loss framing), Negative payoff

**Sense**:
The optimisation direction of a decision problem: `maximise` for payoff-framed problems and `minimise` for loss-framed problems.
_Avoid_: Direction, Objective sign, Mode

**Decision**:
A discrete Bayesian decision problem pairing a belief, a finite set of candidate actions, and either a payoff or positive-loss outcome model.
_Avoid_: Problem, Experiment, Study

### Preferences and Feasibility

**Criterion**:
A scoring rule that collapses posterior payoff draws along the sample dimension into one canonical higher-is-better score per action.
_Avoid_: Metric, Objective, Scorer, Risk measure (a risk measure is one kind of criterion)

**Cash-invariant criterion**:
A criterion satisfying translation invariance, $\rho(Y + c) = \rho(Y) + c$ for any constant $c$, so score differences represent exact monetary or outcome-unit willingness to pay.
_Avoid_: Translation-equivariant criterion, Monetary criterion

**Constraint**:
A feasibility bound (`lower` and/or `upper`) placed on a criterion in the decision's native payoff or loss units; actions outside the bound are excluded from selection.
_Avoid_: Filter, Guardrail, Feasibility rule

### Value of Information

**EVPI (Expected Value of Perfect Information)**:
The maximum amount a decision-maker should pay to resolve all uncertainty before acting, generalised in `wager` to any cash-invariant criterion as $\rho(\max_a Y_a) - \max_a \rho(Y_a)$.
_Avoid_: VoPI (use EVPI consistently in the API; refer to "risk-aware EVPI" when evaluated under non-neutral criteria)

**EVPPI (Expected Value of Partial Perfect Information)**:
The expected gain from resolving uncertainty in a specified subset of belief parameters before acting, keeping all remaining uncertainty unresolved.
_Avoid_: Partial EVPI, Sub-EVPI

**EVSI (Expected Value of Sample Information)**:
The expected gain from observing finite, noisy data from a proposed study or experiment before acting.
_Avoid_: Sample VoI, Study value

**ENBS (Expected Net Benefit of Sampling)**:
The expected net value of running a proposed study after subtracting its cost in the decision's native outcome units: $\text{EVSI} - \text{cost}$.
_Avoid_: Net EVSI, Study ROI

**Smoother**:
A conditional-expectation estimator that predicts $\mathbb{E}[Y_a \mid X]$ for all candidate actions from parameters or simulated study summaries.
_Avoid_: Regressor, Surrogate, Metamodel

**Cross-fitting**:
Evaluating an information-conditioned decision rule on held-out posterior folds (split by MCMC chain when available) against realised payoffs to prevent upward Jensen overfitting bias.
_Avoid_: Cross-validation (reserve cross-validation for hyperparameter tuning such as GCV)

### Monte Carlo Uncertainty

**MCSE (Monte Carlo standard error)**:
The standard error of an estimated score, score contrast, or Value of Information quantity due to finite posterior draws, accounting for MCMC autocorrelation and common random numbers across actions.
_Avoid_: Standard error, Uncertainty

**ESS (Effective sample size)**:
The equivalent number of independent draws supporting a Monte Carlo estimate, computed via split-chain diagnostics on MCMC draws.
_Avoid_: Sample size, Draw count
