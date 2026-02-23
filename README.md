# PowerBI Agentic RAG

> Natural language → DAX query generation against Power BI semantic models,  
> powered by a **LangGraph ReAct agent**, multi-LLM support, and **Plotly auto-visualization**.

Mirrors the architecture of [agentic-rag-bq-chat-app](https://github.com/dinesh0666/agentic-rag-bq-chat-app) but replaces BigQuery with the **Microsoft Power BI REST API + DAX** — fully cross-platform, zero .NET dependency.

---

## Features

- **Natural language → DAX** — ask questions in plain English; the agent generates and executes DAX
- **Full semantic model context** — tables, columns, measures (with expressions), relationships all embedded for RAG
- **One-time schema embedding** — schema is indexed once at startup; re-indexed automatically when the dataset is refreshed in Power BI Service
- **Agentic workflow** — LangGraph ReAct agent with tool-calling (no hard-coded pipeline)
- **Multi-LLM** — Gemini, OpenRouter, Ollama; automatic fallback on quota errors
- **Auto-visualization** — Plotly charts auto-selected from query results
- **Streamlit chat UI + CLI**
- **Docker-ready** — single `docker-compose up`

---

## Architecture

```
User Question
    ↓
System prompt (RAG: relevant schema chunks from vector store)
    ↓
LangGraph ReAct Agent
    ├── search_schema()       ← cosine search over embedded DMV chunks
    ├── list_tables()         ← enumerate semantic model tables
    ├── execute_dax()         ← run DAX via REST API (self-corrects up to 3×)
    ├── get_relationships()   ← table relationships for RELATED / USERELATIONSHIP
    ├── calculate_metric()    ← YAML-defined business KPIs
    └── search_past_queries() ← episodic memory (semantic search over chat)
    ↓
Auto-visualization (Plotly)
    ↓
Natural-language narrative (LLM)
```

### Schema embedding strategy

1. **Startup**: DMV queries fetch the full semantic model — tables, columns, data types, measure DAX expressions, relationships.
2. **Embedding**: Every entity becomes a searchable chunk (`sentence-transformers/all-MiniLM-L6-v2`).
3. **Query time**: Cosine similarity retrieves only the relevant chunks → injected into the LLM prompt.
4. **Refresh detection**: The connector polls `GET /datasets/{id}/refreshes` to detect when the Power BI dataset has been updated; the schema is re-embedded automatically (throttled to once per 5 minutes by default).

**Multi-dataset support**: ChromaDB keeps one persistent collection per `(workspace_id, dataset_id)` pair — fully isolated. Restarts skip re-embedding if the dataset hasn't been refreshed since the last run.

```
data/chroma/
  pbi_<workspace_id>_<dataset_id>/   ← Retail dataset
  pbi_<workspace_id>_<dataset_id>/   ← Finance dataset
  meta/
    pbi_<...>.json                   ← last refresh timestamp (survives restarts)
```

---

## Why not the SemanticModelMCPServer (.NET / XMLA)?

[`microsoft/fabric-toolbox/SemanticModelMCPServer`](https://github.com/microsoft/fabric-toolbox/tree/main/tools/SemanticModelMCPServer) is an excellent tool for VS Code Copilot Chat workflows. It connects to Power BI via the **XMLA endpoint** using `.NET` Analysis Services client libraries (`Microsoft.AnalysisServices.AdomdClient`).

The **only reason** it uses `.NET` is to run DAX DMV (Dynamic Management Views) queries over XMLA. The Power BI REST API exposes the identical `executeQueries` endpoint which accepts the same DMV queries (`$SYSTEM.TMSCHEMA_TABLES`, `$SYSTEM.TMSCHEMA_MEASURES`, etc.) without any `.NET` dependency.

| Capability | XMLA + .NET | REST API (`executeQueries`) |
|---|---|---|
| Tables / columns / measures | ✅ | ✅ Same data |
| Measure DAX expressions | ✅ | ✅ `$SYSTEM.TMSCHEMA_MEASURES` |
| Relationships | ✅ | ✅ `$SYSTEM.TMSCHEMA_RELATIONSHIPS` |
| TMSL model write-back | ✅ | ❌ (not needed for read+query) |
| Works on macOS / Linux / Docker | ❌ | ✅ Pure Python |

This project is a **read + query** tool. TMSL write-back is not required, so we gain full cross-platform portability (macOS, Linux, Docker) at zero `.NET` cost.

---

## Quickstart

### 1. Azure AD setup

Register an app in Azure AD and grant it `Dataset.Read.All` permission on the Power BI API. Add the service principal as a **Member** of your Power BI workspace.

```
AZURE_TENANT_ID     — your tenant / directory ID
AZURE_CLIENT_ID     — application (client) ID
AZURE_CLIENT_SECRET — client secret value
```

### 2. Configure

```bash
cp .env.example .env
# Fill in Azure + Power BI credentials

cp configs/retail_config.yaml configs/client_config.yaml
# Fill in workspace_id and dataset_id
```

### 3. Run

```bash
# Quick setup (creates venv, installs deps)
bash setup.sh

# Validate credentials
make validate

# Streamlit UI
make run

# CLI
make cli

# Docker
make docker-up
```

---

## Configuration

`configs/client_config.yaml`:

```yaml
client:
  name: "Retail Co"
  domain: "Retail analytics — Sales, Products, Customers, Stores"

powerbi:
  workspace_id: "<YOUR_WORKSPACE_ID>"
  dataset_id: "<YOUR_DATASET_ID>"
```

> **KPI measures** are auto-discovered from the semantic model via
> `$SYSTEM.TMSCHEMA_MEASURES` — no manual definition needed.

---

## Project structure

```
powerbi-agentic-rag/
├── src/
│   ├── agents/
│   │   ├── orchestrator.py   # LangGraph ReAct agent
│   │   └── tools.py          # search_schema, execute_dax, get_relationships …
│   ├── connectors/
│   │   └── powerbi.py        # REST API + DMV schema discovery
│   ├── knowledge/
│   │   └── schema_store.py   # Embedding index + refresh detection
│   ├── llm/providers.py      # Gemini, OpenRouter, Ollama
│   ├── config/manager.py     # YAML config loader
│   ├── storage/chat_history.py  # In-memory / SQLite chat history
│   └── visualization/charts.py  # Plotly auto-viz
├── configs/
│   ├── retail_config.yaml
│   └── finance_config.yaml
├── app.py                    # Streamlit UI
├── cli.py                    # CLI interface
├── examples.py               # Programmatic examples
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── setup.sh
└── .env.example
```

---

## Environment variables

| Variable | Description |
|---|---|
| `AZURE_TENANT_ID` | Azure AD tenant ID |
| `AZURE_CLIENT_ID` | Azure AD app client ID |
| `AZURE_CLIENT_SECRET` | Azure AD client secret |
| `POWERBI_WORKSPACE_ID` | Power BI workspace GUID |
| `POWERBI_DATASET_ID` | Power BI dataset GUID |
| `LLM_PROVIDER` | `gemini` / `openrouter` / `ollama` |
| `LLM_MODEL` | Model name (e.g. `gemini-2.0-flash`) |
| `GEMINI_API_KEY` | Google AI Studio key |
| `OPENROUTER_API_KEY` | OpenRouter key |
| `OLLAMA_BASE_URL` | Ollama server URL (default `http://localhost:11434`) |
| `LLM_FALLBACK_PROVIDER` | Fallback LLM on quota errors |
| `CONFIG_PATH` | Path to YAML config (default `./configs/client_config.yaml`) |
| `CHROMA_PATH` | ChromaDB directory — schema store + chat history (default `./data/chroma`) |

---

## License

MIT
