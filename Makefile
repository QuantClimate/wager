.PHONY: install check test help

install: ## Install dependencies with uv
	@uv sync --dev

check: ## Run lockfile, ruff, and ty checks
	@uv lock --locked
	@uv run ruff check .
	@uv run ruff format --check .
	@uv run ty check

test: ## Run unit tests with branch coverage
	@uv run python -m pytest -W error -rsx --cov --cov-branch --cov-config=pyproject.toml --cov-report=xml

help: ## Show available targets
	@uv run python -c "import re; \
	[print(f'\033[36m{m[0]:<16}\033[0m {m[1]}') for m in re.findall(r'^([a-zA-Z_-]+):.*?## (.*)$$', open('Makefile').read(), re.M)]"

.DEFAULT_GOAL := help
