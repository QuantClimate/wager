.PHONY: install check test docs docs-ci docs-serve docs-clean help

install: ## Install dependencies with uv
	@uv sync --dev

check: ## Run lockfile, ruff, and ty checks
	@uv lock --locked
	@uv run ruff check .
	@uv run ruff format --check .
	@uv run ty check

test: ## Run unit tests with branch coverage
	@uv run python -m pytest -W error -rsx --cov --cov-branch --cov-config=pyproject.toml --cov-report=xml

docs: ## Build Sphinx/MyST-NB docs (executes and caches notebooks)
	@uv run --group docs sphinx-build -b html -d docs/_build/doctrees docs docs/_build/html

docs-ci: ## Build docs with warnings as errors (CI gate)
	@uv run --group docs sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html

docs-serve: docs ## Serve built docs locally on :8000
	@uv run --group docs python -m http.server 8000 --directory docs/_build/html

docs-clean: ## Remove built docs (keeps notebook execution cache)
	@rm -rf docs/_build/html docs/_build/doctrees docs/reference/generated

help: ## Show available targets
	@uv run python -c "import re; \
	[print(f'\033[36m{m[0]:<16}\033[0m {m[1]}') for m in re.findall(r'^([a-zA-Z_-]+):.*?## (.*)$$', open('Makefile').read(), re.M)]"

.DEFAULT_GOAL := help
