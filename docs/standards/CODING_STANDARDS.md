# Coding Standards

Judgement-call standards for reviewing changes in `wager`. Mechanical rules (linting, formatting, typing, banned imports, dependency floors) are enforced by Ruff, `ty`, pre-commit, and CI — skip anything tooling already checks.

## Validate early at the boundary

- Model user-facing configs, criteria, and results as frozen, keyword-only Pydantic `BaseModel`s (`ConfigDict(frozen=True, extra="forbid")`, `Field(..., allow_inf_nan=False)` for numeric bounds).
- Decorate public entrypoints with Pydantic `@validate_call` so invalid arguments fail at call time rather than downstream.
- Default to keyword-only parameters (`*`) on public classes and functions unless a single primary positional input is unmistakable (e.g., `Belief.from_dataset(ds)`, `from_callable(fn)`).
- Catch invalid states upfront through types and boundary validation rather than guarding or testing every downstream end state.

## Design away runtime type-branching

- Both `if isinstance(...)` ladders and `functools.singledispatch` registries are design smells: dispatch hides control flow and is harder to debug than explicit types, while `if-else` type ladders signal a missing seam.
- Resolve type variation through the design itself: put behaviour on the owning type or `Protocol`, use explicit named constructors (`from_dataframe`, `from_datatree`, `from_payoffs`), or narrow the accepted input type.

## Centralised constants and shared types

- Put every hardcoded dimension name, default value, and sentinel in `src/wager/config.py` on `_Constants`, and import it internally as `from wager.config import Constants as C`.
- Put shared type aliases, `Literal`s, and `TypeVar`s in `src/wager/types.py`.

## Dependencies

- Prefer established, well-maintained libraries (`xarray`, `narwhals`, `pydantic`, `arviz-stats`, `arch`) over hand-rolling statistical diagnostics, bootstraps, or DataFrame adapters.
- Keep core framework-agnostic: never couple core modules to a PPL or plotting backend (`arviz`, `pymc`, `jax`, `matplotlib`, `polars`).

## Language and framing

- Use **British English** across the entire repository: identifiers, `Literal` values, docstrings, error messages, tests, and prose (`maximise`/`minimise`, `normalise`, `centred`).
- Keep `Criterion` canonical higher-is-better; expose positive-loss framing only at the `Decision` boundary.

## Documentation

- Follow `docs/standards/WRITING_STANDARDS.md` for prose style, precision, MyST-NB notebook output, and citation conventions.
- Write Google-style docstrings (`Attributes:`, `Args:`, `Returns:`, `Raises:`) for every public class, Pydantic `BaseModel`, protocol, method, property, and function in `src/wager/`, matching `sphinx.ext.napoleon` in `docs/conf.py` and Ruff's `D` lint rules.

## Scope and PR discipline

- Focus on clean seams, scaffolding, and composition over speculative subclasses or convenience properties.
- Keep PRs small and single-purpose: target 200–400 lines changed, with a hard ceiling of 800 lines.
