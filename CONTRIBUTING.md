# Contributing to wager

Contributions of bug reports, documentation improvements, and code changes are welcome. Before starting work on a substantial feature or API change, please open an issue on [GitHub Issues](https://github.com/QuantClimate/wager/issues) so the design and scope can be aligned early.

## Development environment

`wager` uses `uv` for dependency management and requires Python 3.12 or later. Clone your fork and install the development environment with `make install` (which runs `uv sync --dev`). If you use `pre-commit`, install the repository hooks with `pre-commit install` so YAML, TOML, Ruff, and `ty` checks run before each commit.

## Verification

Every pull request runs the full quality, test, dependency-floor, and documentation suites in CI. Before opening a pull request, run the local equivalents from the repository root:

```bash
make check
make test
make test-floors
make docs-ci
```

The `make test-floors` target resolves the lowest declared direct dependencies in `pyproject.toml`, runs the test suite against them, and then restores the locked environment. To preview documentation locally on port 8000, run `make docs-serve`.

## Standards

Code reviews evaluate changes against [docs/standards/CODING_STANDARDS.md](docs/standards/CODING_STANDARDS.md), including early boundary validation with Pydantic, avoiding runtime type-branching, keeping core modules framework-agnostic, and using British English across identifiers, error messages, and tests. Documentation, tutorials, and docstrings follow [docs/standards/WRITING_STANDARDS.md](docs/standards/WRITING_STANDARDS.md).

Keep pull requests small and single-purpose, targeting roughly 200 to 400 lines changed, and include unit tests for any new or modified behaviour.
