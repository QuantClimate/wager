# ADR-0002: Top-level `from_callable` instead of `Criterion.from_callable`

- **Status:** Accepted

## Context

Users need a lightweight way to wrap a custom callable as a `Criterion` without writing a class.

## Decision

Expose `wager.from_callable(fn, *, name=None)` at module level rather than as a `@staticmethod` on `Criterion(Protocol)`.

## Consequences

- `isinstance(obj, Criterion)` continues to work for every custom implementation. Adding a `@staticmethod` to a `@runtime_checkable Protocol` causes Python's runtime protocol check to require that attribute on all implementers, breaking `isinstance`.
