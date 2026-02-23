# ── PowerBI Agentic RAG Makefile ──────────────────────────────────────────

.PHONY: setup install run cli test docker-build docker-up docker-down schema lint clean

# ── Local dev ───────────────────────────────────────────────────────────────

setup: ## Create venv, install deps, validate credentials
	@echo "Setting up PowerBI Agentic RAG..."
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt
	@echo ""
	@echo "✅ Setup complete. Next steps:"
	@echo "  1. Copy .env.example to .env and fill in your credentials"
	@echo "  2. Copy configs/retail_config.yaml to configs/client_config.yaml and adjust"
	@echo "  3. Run: make run"

install: ## Install / update dependencies
	pip install -r requirements.txt

run: ## Launch Streamlit chat UI (http://localhost:8501)
	streamlit run app.py --server.port 8501

cli: ## Interactive CLI REPL
	python cli.py

schema: ## Print schema index summary (validates credentials + connectivity)
	python cli.py --schema

validate: ## Validate Azure + Power BI credentials only
	@python -c "from dotenv import load_dotenv; load_dotenv(); from src.connectors import PowerBIConnector; c = PowerBIConnector(); info = c.get_dataset_info(); print('Connected:', info); tables = c.get_tables(); print(f'Tables found: {len(tables)}')"

# ── Testing ──────────────────────────────────────────────────────────────────

test: ## Run tests
	python -m pytest tests/ -v

# ── Docker ───────────────────────────────────────────────────────────────────

docker-build: ## Build Docker image
	docker build -t powerbi-agentic-rag .

docker-up: ## Start with Docker Compose
	docker-compose up -d
	@echo "✅ Running at http://localhost:8501"

docker-down: ## Stop Docker Compose
	docker-compose down

docker-logs: ## Stream Docker logs
	docker-compose logs -f

# ── Code quality ─────────────────────────────────────────────────────────────

lint: ## Lint with ruff
	ruff check src/ app.py cli.py examples.py

format: ## Format with black
	black src/ app.py cli.py examples.py

# ── Cleanup ──────────────────────────────────────────────────────────────────

clean: ## Remove caches and artefacts
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -f .schema_cache.npz .schema_meta.json *.db

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
