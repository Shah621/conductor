SHELL := /bin/bash
.DEFAULT_GOAL := help
RUN := uv run --no-sync
PORT ?= 8000
DEV_KEY ?= ck_dev_local_only_change_me

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

.PHONY: setup
setup: ## Create the environment (Python 3.12 + locked dependencies)
	uv sync --frozen
	$(RUN) pre-commit install || true

.PHONY: lint
lint: ## ruff + mypy + lockfile check
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests
	$(RUN) mypy
	uv lock --check

.PHONY: format
format: ## Auto-format
	$(RUN) ruff format src tests
	$(RUN) ruff check --fix src tests

.PHONY: test
test: ## Unit + in-process end-to-end tests (no services, ~30 s)
	$(RUN) pytest -q

.PHONY: test-slow
test-slow: ## Real worker processes, one SIGKILLed mid-run
	$(RUN) pytest -q -m slow

.PHONY: test-integration
test-integration: ## PostgreSQL store tests (`make up-deps` first)
	CONDUCTOR_TEST_DATABASE_URL=postgresql://conductor:conductor@localhost:5432/conductor $(RUN) pytest -q -m integration

.PHONY: smoke
smoke: ## Real processes over HTTP: mock Claude API + API + 2 workers (~1 min)
	bash scripts/smoke.sh

.PHONY: eval
eval: ## Agent eval on the helpdesk suite (offline model unless Claude credentials are set)
	$(RUN) conductor eval configs/evals/helpdesk.yaml

.PHONY: dev
dev: ## API + embedded worker + UI on :8000 (SQLite)
	CONDUCTOR_API_KEYS=$(DEV_KEY):default CONDUCTOR_EMBEDDED_WORKER=true $(RUN) conductor serve --port $(PORT)

.PHONY: worker
worker: ## A standalone worker
	$(RUN) conductor worker

.PHONY: demo
demo: ## Run the research workflow in the terminal (you approve publication)
	$(RUN) conductor run research_report -i '{"question": "How do durable execution engines make AI agents reliable?"}'

.PHONY: up
up: ## Full stack: Postgres + API + 2 workers + Prometheus + Grafana
	docker compose up -d --build

.PHONY: up-deps
up-deps: ## Only PostgreSQL
	docker compose up -d postgres

.PHONY: down
down: ## Stop the stack
	docker compose --profile observability down

.PHONY: clean
clean: ## Remove caches and local state
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov conductor.db* conductor-helpdesk.db* data reports
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
