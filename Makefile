# Overridable variables: make grid CONFIG=exp/config/x.yaml JOBS=4
CONFIG ?= exp/config/prototype.yaml
JOBS   ?= $(shell nproc)
CSV    ?= $(shell ls -t results/*.csv 2>/dev/null | head -1)

.DEFAULT_GOAL := help
.PHONY: help sync test test-all grid figs clean

help: ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  %-10s %s\n", $$1, $$2}'
	@echo ""
	@echo "Variables: CONFIG JOBS CSV"

sync: ## Install dependencies into .venv via uv
	uv sync

test: ## Fast tests
	uv run pytest -q -m "not slow"

test-all: ## All tests, including prototype reproduction (minutes)
	uv run pytest -q

grid: ## Run the CONFIG grid and write CSV + meta to results/
	uv run exp/run_grid.py $(CONFIG) --jobs $(JOBS)

figs: ## Make figures from the most recent CSV (or CSV=...) in figs/<name>/
	uv run exp/make_figures.py $(CSV)

clean: ## Remove caches (does not delete results/)
	rm -rf .pytest_cache **/__pycache__
