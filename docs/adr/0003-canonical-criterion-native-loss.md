# ADR-0003: Canonical higher-is-better `Criterion`, native positive-loss `Decision`

- **Status:** Accepted

## Context

Practitioners often model positive losses (`minimise`), while risk measures (`CVaR`, `MeanCVaR`, `CARA`) are cleaner when implemented once for a single orientation.

## Decision

Keep the `Criterion` seam strictly higher-is-better (payoffs). Handle positive-loss framing (`loss=` / `from_losses`) at the `Decision` boundary by negating payoffs into `Criterion` and negating reported values back to positive losses with `sense="minimise"`.

## Consequences

- Every built-in and user-defined `Criterion` implements one canonical orientation.
- Loss-framed results report intuitive positive losses where lower is better.
