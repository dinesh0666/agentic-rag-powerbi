"""
PowerBI Agentic RAG Orchestrator — LangGraph ReAct agent.

Architecture:
  1. SchemaVectorStore indexes the full Power BI semantic model (tables,
     columns, measures, relationships) via DMV queries at startup.
     Re-indexes automatically when the dataset is refreshed in the Service.
  2. LangGraph ReAct agent autonomously selects and sequences tools:
       search_schema, list_tables, execute_dax,
       search_past_queries, calculate_metric, get_relationships
  3. DAX self-correction loop lives inside execute_dax (up to 3 retries).
  4. After data is retrieved, a streaming LLM call narrates the result.
  5. Plotly auto-visualization is generated from the returned DataFrame.
"""

import json
import os
from typing import Any, Dict, Generator, Optional

import pandas as pd
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

from ..config import ConfigManager
from ..connectors import PowerBIConnector
from ..knowledge import SchemaVectorStore
from ..llm import LLMFactory
from ..visualization import DataVisualizer
from .tools import build_tools

_TOOL_STATUS = {
    "search_schema":       "Searching schema knowledge base...",
    "list_tables":         "Listing available tables...",
    "execute_dax":         "Executing DAX query on Power BI...",
    "search_past_queries": "Searching conversation memory...",
    "get_relationships":   "Fetching table relationships...",
    "calculate_metric":    "Calculating metric...",
}

_TOOL_EMOJI = {
    "search_schema":       "🔍",
    "list_tables":         "📋",
    "execute_dax":         "⚡",
    "search_past_queries": "🕑",
    "get_relationships":   "🔗",
    "calculate_metric":    "🧮",
}

# Cost per million tokens (input, output). None = free/unknown.
_COST_PER_MILLION: Dict[str, Dict[str, float]] = {
    "gemini-2.0-flash":        {"input": 0.075,  "output": 0.30},
    "gemini-2.0-flash-lite":   {"input": 0.0375, "output": 0.15},
    "gemini-1.5-flash":        {"input": 0.075,  "output": 0.30},
    "gemini-1.5-pro":          {"input": 1.25,   "output": 5.00},
    "gemini-2.5-pro":          {"input": 1.25,   "output": 10.00},
    "openai/gpt-4o-mini":      {"input": 0.15,   "output": 0.60},
    "openai/gpt-4o":           {"input": 2.50,   "output": 10.00},
    "meta-llama/llama-3.1-8b": {"input": 0.06,   "output": 0.06},
}


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    """Return estimated USD cost or None if model not in table."""
    rates = _COST_PER_MILLION.get(model)
    if not rates:
        # fuzzy match on first word
        key = next((k for k in _COST_PER_MILLION if model.lower().startswith(k.split("/")[-1].split("-")[0])), None)
        rates = _COST_PER_MILLION.get(key) if key else None
    if not rates:
        return None
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


class PowerBIAgenticRAG:
    """
    Agentic RAG for Power BI — natural language → DAX → result → narrative.

    The LLM autonomously decides which tools to call in what order;
    no hard-coded SQL/DAX pipeline.
    """

    def __init__(
        self,
        config_manager: ConfigManager,
        pbi_connector: PowerBIConnector,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        ollama_url: Optional[str] = None,
        chat_history=None,
    ):
        self.config_manager = config_manager
        self.pbi_connector = pbi_connector
        self.primary_provider = llm_provider or os.getenv("LLM_PROVIDER", "gemini")
        self.fallback_provider = os.getenv("LLM_FALLBACK_PROVIDER", "openrouter")
        self.using_fallback = False
        self.fallback_llm = None
        self.visualizer = DataVisualizer()
        self.chat_history = chat_history

        # Runtime LLM overrides (from UI)
        self._llm_model = llm_model or os.getenv("LLM_MODEL") or None
        self._llm_api_key = llm_api_key or None
        self._ollama_url = ollama_url or None

        # Primary LLM
        self.llm = LLMFactory.get_llm(
            provider_name=self.primary_provider,
            model=self._llm_model,
            api_key=self._llm_api_key,
            ollama_url=self._ollama_url,
            temperature=0.1,
        )

        # Schema RAG — one pgvector dataset_key per (workspace_id, dataset_id)
        # Prefer values from the live connector over the config file so the UI
        # can switch datasets without a config change.
        self.schema_store = SchemaVectorStore(
            workspace_id=pbi_connector.workspace_id or config_manager.get_powerbi_config().workspace_id,
            dataset_id=pbi_connector.dataset_id or config_manager.get_powerbi_config().dataset_id,
        )
        self._warm_up_schema_store()

        # Cache slow/static values so _build_system_prompt is cheap per query
        self._dataset_name: str = self._fetch_dataset_name()
        self._domain_ctx: str = self._fetch_domain_ctx()
        self._calc_ctx: str = self._fetch_calc_ctx()

        # Build ReAct agent
        self._rebuild_agent()

        # Prime Ollama KV cache in background so first user query is fast
        self._warm_up_llm()

    # ------------------------------------------------------------------
    # LLM helpers
    # ------------------------------------------------------------------

    def _warm_up_llm(self) -> None:
        """Fire a tiny LLM call in a background daemon thread to prime the model cache."""
        import threading

        def _ping():
            try:
                print("[LLM] Warming up model cache...")
                self._get_llm().invoke("Hi")
                print("[LLM] Warm-up complete.")
            except Exception as e:
                print(f"[LLM] Warm-up failed (non-fatal): {e}")

        threading.Thread(target=_ping, daemon=True).start()

    def _get_llm(self):
        if self.using_fallback:
            if self.fallback_llm is None:
                try:
                    print(f"[INFO] Initialising fallback LLM: {self.fallback_provider}")
                    self.fallback_llm = LLMFactory.get_llm(
                        provider_name=self.fallback_provider, temperature=0.1
                    )
                except Exception as e:
                    print(f"[ERROR] Fallback LLM init failed: {e}")
                    self.using_fallback = False
                    return self.llm
            return self.fallback_llm
        return self.llm

    def _handle_llm_error(self, error: Exception) -> bool:
        msg = str(error).lower()
        if any(k in msg for k in ["resource_exhausted", "quota", "rate limit", "429", "503"]):
            if not self.using_fallback:
                print(f"[WARNING] Primary LLM failed: {error}")
                print(f"[INFO] Switching to fallback: {self.fallback_provider}")
                self.using_fallback = True
                return True
        return False

    # ------------------------------------------------------------------
    # Schema warm-up: DMV queries → embedding
    # ------------------------------------------------------------------

    def _warm_up_schema_store(self) -> None:
        print("[RAG] Warming up schema store from Power BI semantic model...")
        self.warm_up_error: Optional[str] = None
        try:
            self.schema_store.index_from_connector(self.pbi_connector)

            # Optionally embed domain context from config
            try:
                domain = self.config_manager.get_domain_context() or ""
                if domain:
                    self.schema_store.index_domain_context(domain)
            except Exception:
                pass

            summary = self.schema_store.summary()
            print(
                f"[RAG] Schema store ready: {summary['total_chunks']} chunks "
                f"({summary['by_type']}) — dataset_key: {summary['dataset_key']}"
            )
        except Exception as e:
            self.warm_up_error = str(e)
            print(f"[WARNING] Schema store warm-up failed: {e}")
            print("[WARNING] Agent will still work but schema context will be limited.")

    # ------------------------------------------------------------------
    # Cached static context helpers (called once at startup)
    # ------------------------------------------------------------------

    def _fetch_dataset_name(self) -> str:
        try:
            return self.pbi_connector.get_dataset_info().get("name", "unknown")
        except Exception:
            return "unknown"

    def generate_example_questions(self, n: int = 5) -> list:
        """
        Generate dataset-specific example questions from the indexed schema.
        Results are persisted to disk so page refreshes load instantly.
        Falls back to a generic set if schema is empty or LLM fails.
        """
        import json as _json
        import pathlib as _pathlib

        # Disk cache keyed by dataset id so different datasets don't collide
        dataset_id = getattr(self.pbi_connector, "dataset_id", None) or "default"
        cache_dir = _pathlib.Path(os.getenv("CHROMA_PATH", "./data/chroma")) / "meta"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"example_questions_{dataset_id}.json"

        if cache_file.exists():
            try:
                cached = _json.loads(cache_file.read_text())
                if isinstance(cached, list) and cached:
                    print(f"[EXAMPLES] Loaded {len(cached)} questions from disk cache")
                    return cached
            except Exception:
                pass

        try:
            # Get a broad schema sample covering tables, columns, measures
            schema_ctx = self.schema_store.get_relevant_schema_context(
                "tables columns measures", k=30
            )
            if not schema_ctx.strip():
                raise ValueError("Empty schema context")

            prompt = (
                f"You are a data analyst. Here is the schema of a Power BI dataset named \"{self._dataset_name}\":\n\n"
                f"{schema_ctx}\n\n"
                f"Generate exactly {n} diverse, specific example questions a business user might ask "
                f"about this dataset. Cover different question types: trends, comparisons, top-N, totals, "
                f"and breakdowns. Use actual table and column names from the schema above.\n"
                f"Return ONLY a numbered list like:\n1. Question one\n2. Question two\n..."
            )
            resp = self._get_llm().invoke(prompt)
            text = (resp.content if hasattr(resp, "content") else str(resp)).strip()

            # Parse numbered list
            import re as _re
            questions = [
                _re.sub(r"^\d+[\.\)\:]\s*", "", line).strip()
                for line in text.splitlines()
                if _re.match(r"^\d+[\.\)\:]", line.strip())
            ]
            if questions:
                print(f"[EXAMPLES] Generated {len(questions)} example questions for dataset '{self._dataset_name}'")
                result = questions[:n]
                try:
                    cache_file.write_text(_json.dumps(result))
                except Exception:
                    pass
                return result
        except Exception as e:
            print(f"[EXAMPLES] Failed to generate questions ({e}), using generic fallback")

        # Generic fallback — no dataset name or column references
        return [
            "What are the top 10 records by the main metric?",
            "Show me the trend over time",
            "Which category has the highest total?",
            "Compare values across different groups",
            "What is the overall summary of the data?",
        ]

    def _fetch_domain_ctx(self) -> str:
        try:
            return self.config_manager.get_domain_context() or ""
        except Exception:
            return ""

    def _fetch_calc_ctx(self) -> str:
        try:
            return self.config_manager.get_calculation_context() or ""
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Agent builder
    # ------------------------------------------------------------------

    def _rebuild_agent(self) -> None:
        llm = self._get_llm()
        tools = build_tools(
            pbi_connector=self.pbi_connector,
            schema_store=self.schema_store,
            chat_history=self.chat_history,
            llm=llm,
        )
        self._tools = tools
        self.agent = create_react_agent(llm, tools)
        print(f"[AGENT] ReAct agent built with {len(tools)} tools")

    # ------------------------------------------------------------------
    # System prompt (RAG-augmented)
    # ------------------------------------------------------------------

    def _build_system_prompt(self, query: str, previous_df=None) -> str:
        # Fetch schema context per-query (cheap pgvector cosine search)
        # k=25 captures all relevant chunks even for wider schemas
        rag_context = self.schema_store.get_relevant_schema_context(query, k=25)

        # Build previous-data context block when the caller provides a DataFrame
        prev_data_section = ""
        if previous_df is not None and not previous_df.empty:
            cols = list(previous_df.columns)
            sample = previous_df.head(3).to_string(index=False)
            prev_data_section = f"""
## Data From Previous Query (already retrieved — {len(previous_df)} rows)
Columns: {cols}
Sample rows:
{sample}

IMPORTANT: If the user is asking for a different view or chart of this data (e.g. group by quarter,
different chart type, top-N filter), write a NEW targeted DAX query using the SAME table/columns shown
above — do NOT call search_schema, the columns are already known.
"""

        return f"""You are an expert Power BI data analyst with deep DAX knowledge.
Your job is to answer the user's question using the available tools.

{self._domain_ctx}

Power BI Dataset: {self._dataset_name}
Workspace ID: {self.pbi_connector.workspace_id}
Dataset ID: {self.pbi_connector.dataset_id}

## Schema context (pre-loaded — use this directly)
{rag_context}

{self._calc_ctx}

## DAX Writing Guidelines
1. The schema context above is already loaded — go straight to execute_dax using the column/table names shown.
   Do NOT call search_schema unless you need a very specific column that is completely absent from the schema above.
   NEVER call search_schema more than once per query.
2. Use fully qualified Table[Column] references — never bare column names.
3. Start every data query with EVALUATE.
4. Prefer existing measures over recreating them in DAX.
5. For joins use RELATED()/RELATEDTABLE(); call get_relationships only if you need join details not in the schema.
6. Use SUMMARIZECOLUMNS for grouped aggregations.
7. Execute ONE DAX query per user question. The tool already self-corrects internally up to 3 times — once you call execute_dax, NEVER call it again regardless of the result. If it returns status=failed, apologise and explain the issue to the user.
8. Keep your final answer concise: 2-4 sentences, lead with key numbers.
9. Do NOT repeat raw data in your response — the UI renders charts automatically.
10. NEVER loop on tools. If a tool returns no useful result, make your best attempt with what you have or tell the user what information is missing.
11. Date filters: do NOT add YEAR() or date range filters unless the user explicitly asks for a specific period.
{prev_data_section}"""

    # ------------------------------------------------------------------
    # Smart data-reuse router
    # ------------------------------------------------------------------

    def _route_query(self, query: str, previous_df: pd.DataFrame) -> str:
        """
        Fast LLM call: decide how to handle a follow-up question.
        Returns one of: 'reuse' | 'analyze' | 'fetch'
        """
        cols = list(previous_df.columns)
        sample = previous_df.head(3).to_string(index=False)
        prompt = (
            f"You are a routing assistant deciding how to handle a follow-up question.\n\n"
            f"Existing data columns: {cols}\n"
            f"Sample rows:\n{sample}\n\n"
            f"User follow-up: {query}\n\n"
            f"Choose exactly one route:\n"
            f"- 'reuse'   : User wants a DIFFERENT VIEW of the same data — different chart type, "
            f"group by quarter/week/category already in data, top-N filter, sort, percentage, ratio, "
            f"or any calculation on existing columns.\n"
            f"- 'analyze' : User wants INSIGHT or OPINION about the existing data — "
            f"'what is your take', 'explain', 'summarize', 'what does this mean', "
            f"'which is best/worst', 'why', 'tell me about'. No chart needed.\n"
            f"- 'fetch'   : User needs DIFFERENT DATA — different time period, different metric "
            f"not in columns, different dimension/entity, or says 'last year / this month / compare'.\n\n"
            f"Reply with exactly one word: reuse OR analyze OR fetch."
        )
        try:
            resp = self._get_llm().invoke(prompt)
            decision = (resp.content if hasattr(resp, "content") else str(resp)).strip().lower()
            if "reuse" in decision:
                result = "reuse"
            elif "analyze" in decision or "analyse" in decision:
                result = "analyze"
            else:
                result = "fetch"
            print(f"[ROUTER] '{query[:60]}' → {result}")
            return result
        except Exception as e:
            print(f"[ROUTER] Error: {e} — defaulting to fetch")
            return "fetch"

    def _apply_pandas_transform(self, query: str, df: pd.DataFrame):
        """
        Transform existing DataFrame to answer a follow-up.
        Returns (transformed_df, chart_type).

        Strategy:
          1. Deterministic handlers for common patterns (quarter, top-N, sort, percent)
          2. LLM-generated expression as fallback (with safe builtins)
          3. Original df if everything fails
        """
        import re as _re
        q = query.lower()
        chart_type = self._detect_chart_type(query)

        # Reuse the visualizer's classifier to find dimension/metric columns
        from ..visualization import DataVisualizer
        viz = DataVisualizer()
        dim_cols, metric_cols = viz._classify_numeric(df)
        text_cols = [c for c in df.columns if c not in df.select_dtypes(include=["number"]).columns]

        # Primary metric = highest value range among metric cols
        primary_metric = (
            max(metric_cols, key=lambda c: df[c].max() - df[c].min())
            if metric_cols else None
        )
        # Primary dimension = lowest cardinality column (time axis)
        dim_col = (
            min(dim_cols, key=lambda c: df[c].nunique())
            if dim_cols else (text_cols[0] if text_cols else None)
        )

        # ── 1. Quarter grouping ────────────────────────────────────────
        if any(kw in q for kw in ("qtr", "quarter", "quarterly")):
            # Find an integer column with values 1-12 (month numbers) or 1-4 (already quarters)
            month_col = None
            for c in list(df.select_dtypes(include=["number"]).columns):
                s = df[c].dropna()
                if s.between(1, 12).all() and s.nunique() >= 3:
                    month_col = c
                    break

            if month_col and primary_metric:
                agg_cols = metric_cols if metric_cols else [primary_metric]
                tmp = df.copy()
                # If column already has values 1-4, it may already be quarters
                if tmp[month_col].max() <= 4:
                    tmp["Quarter"] = tmp[month_col].apply(lambda m: f"Q{int(m)}")
                else:
                    tmp["Quarter"] = tmp[month_col].apply(lambda m: f"Q{(int(m)-1)//3+1}")
                result = (
                    tmp.groupby("Quarter", sort=True)[agg_cols]
                    .sum()
                    .reset_index()
                )
                chart_type = "bar"   # qtr-wise → bar is clearest
                return result, chart_type

        # ── 2. Top-N ───────────────────────────────────────────────────
        top_match = _re.search(r"\btop[\s\-]?(\d+)\b", q)
        if top_match and primary_metric:
            n = int(top_match.group(1))
            return df.nlargest(n, primary_metric).reset_index(drop=True), "bar"

        # ── 3. Sort descending / ascending ────────────────────────────
        if any(kw in q for kw in ("sort", "rank", "order")) and primary_metric:
            asc = any(kw in q for kw in ("asc", "ascending", "lowest", "smallest"))
            return df.sort_values(primary_metric, ascending=asc).reset_index(drop=True), chart_type

        # ── 4. Percentage / share ─────────────────────────────────────
        if any(kw in q for kw in ("percent", "%", "share", "proportion")) and primary_metric:
            result = df.copy()
            total = result[primary_metric].sum()
            if total > 0:
                result[f"{primary_metric} %"] = (result[primary_metric] / total * 100).round(2)
                return result, "pie" if "pie" in q else chart_type

        # ── 5. LLM fallback with proper builtins ─────────────────────
        cols = list(df.columns)
        sample = df.head(5).to_string(index=False)
        dtypes = df.dtypes.to_string()
        prompt = (
            f"You have a pandas DataFrame called `df`.\n"
            f"Columns: {cols}\n"
            f"Dtypes:\n{dtypes}\n"
            f"Sample rows:\n{sample}\n\n"
            f"User request: {query}\n\n"
            f"Write a SINGLE Python expression (no assignments, no imports) that transforms `df`.\n"
            f"The expression must return a non-empty DataFrame.\n"
            f"Available: df, pd. Do NOT use lambda — use list comprehensions or .map() with a dict.\n"
            f"Return ONLY the expression, no markdown."
        )
        try:
            resp = self._get_llm().invoke(prompt)
            expr = (resp.content if hasattr(resp, "content") else str(resp)).strip()
            expr = _re.sub(r"^```(?:python)?\s*", "", expr, flags=_re.I)
            expr = _re.sub(r"\s*```$", "", expr).strip()
            expr = _re.sub(r"^(?:expression|result|answer|output):\s*", "", expr, flags=_re.I).strip()
            print(f"[TRANSFORM] LLM expr: {expr[:120]}")
            import builtins
            result = eval(expr, {"df": df, "pd": pd, "__builtins__": builtins})  # noqa: S307
            if isinstance(result, pd.DataFrame) and not result.empty:
                return result, self._detect_chart_type(query)
            print("[TRANSFORM] LLM expression returned non-DataFrame or empty, using original df")
        except Exception as e:
            print(f"[TRANSFORM] LLM failed ({e}), using original df")

        return df, chart_type


    # ------------------------------------------------------------------
    # Primary streaming interface (used by app.py)
    # ------------------------------------------------------------------

    def stream_response(
        self, query: str, previous_df=None
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream the agentic RAG response.

        Yields dicts:
          {"type": "status",      "content": str}
          {"type": "thinking",    "content": str}
          {"type": "dax_ready",   "dax_query": str}
          {"type": "metadata",    "dax_query": str, "data": DataFrame,
                                  "visualization": Figure, "error": str}
          {"type": "text",        "content": str}
          {"type": "token_usage", "input_tokens": int, "output_tokens": int,
                                  "total_tokens": int, "cost_usd": float|None,
                                  "model": str}
          {"type": "error",       "content": str}
        """
        captured_dax: Optional[str] = None
        captured_df: Optional[pd.DataFrame] = None
        captured_calc: Optional[Any] = None
        agent_error: Optional[str] = None
        final_answer: Optional[str] = None
        dax_emitted: bool = False

        # ── Smart router: reuse existing data or go to agent? ──────────
        if previous_df is not None and not previous_df.empty:
            decision = self._route_query(query, previous_df)

            # ── Path: analyze — text insight, no chart ──────────────
            if decision == "analyze":
                yield {"type": "status", "content": "Analyzing existing data..."}
                try:
                    full_data = previous_df.to_string(index=False)
                    narr_prompt = (
                        f"You are a data analyst. The user has the following data:\n\n"
                        f"{full_data}\n\n"
                        f"User question: {query}\n\n"
                        f"Provide a concise, insightful answer (2-4 sentences). "
                        f"Lead with key numbers or observations. Do not repeat raw table data."
                    )
                    narr = self._get_llm().invoke(narr_prompt)
                    narr_text = (narr.content if hasattr(narr, "content") else str(narr)).strip()
                    yield {"type": "metadata", "dax_query": None, "data": None,
                           "visualization": None, "error": None, "calculation_result": None}
                    words = narr_text.split(" ")
                    buf = ""
                    for i, w in enumerate(words):
                        buf += ("" if i == 0 else " ") + w
                        if (i + 1) % 3 == 0 or i == len(words) - 1:
                            yield {"type": "text", "content": buf}
                            buf = ""
                    yield {"type": "token_usage", "input_tokens": 0, "output_tokens": 0,
                           "total_tokens": 0, "cost_usd": 0.0, "model": "local-reuse"}
                    return
                except Exception as ae:
                    print(f"[ANALYZE] Failed ({ae}), falling through to agent")

            # ── Path: reuse — transform + visualize existing df ─────
            elif decision == "reuse":
                yield {"type": "status", "content": "Analyzing existing data..."}
                try:
                    transformed_df, chart_type = self._apply_pandas_transform(query, previous_df)
                    viz = self.visualizer.auto_visualize(transformed_df, chart_type=chart_type)
                    yield {
                        "type": "metadata",
                        "dax_query": None,
                        "data": transformed_df,
                        "visualization": viz,
                        "error": None,
                        "calculation_result": None,
                    }
                    # Brief narrative from LLM
                    narr_prompt = (
                        f"In 1-2 sentences, describe what this result shows. "
                        f"Columns: {list(transformed_df.columns)}, {len(transformed_df)} rows. "
                        f"User asked: {query}"
                    )
                    try:
                        narr = self._get_llm().invoke(narr_prompt)
                        narr_text = (narr.content if hasattr(narr, "content") else str(narr)).strip()
                    except Exception:
                        narr_text = f"Here is the {chart_type or 'result'} based on existing data ({len(transformed_df)} rows)."
                    yield {"type": "text", "content": narr_text}
                    yield {
                        "type": "token_usage",
                        "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                        "cost_usd": 0.0, "model": "local-reuse",
                    }
                    return
                except Exception as reuse_err:
                    print(f"[REUSE] Failed ({reuse_err}), falling through to agent")

        # ── Full agent path ─────────────────────────────────────────────
        total_input_tokens: int = 0
        total_output_tokens: int = 0
        current_model: str = os.getenv("LLM_MODEL", "gemini-2.0-flash")

        try:
            yield {"type": "status", "content": "Thinking and searching schema..."}

            system_msg = SystemMessage(content=self._build_system_prompt(query, previous_df=previous_df))
            human_msg = HumanMessage(content=query)
            input_messages = {"messages": [system_msg, human_msg]}

            # ----------------------------------------------------------
            # Phase 1 — ReAct agent loop
            # stream_mode="messages" → token-by-token; no more waiting for
            # the full LLM generation before the first UI update.
            # ----------------------------------------------------------
            ai_buffer = ""           # accumulates current AI generation
            seen_tools: set = set()  # tool names already announced this turn
            has_tool_call = False    # did this AI turn end with a tool call?

            for chunk, metadata in self.agent.stream(
                input_messages,
                stream_mode="messages",
                config={"recursion_limit": 20},
            ):
                # ── Live token from LLM ──────────────────────────────
                if isinstance(chunk, AIMessageChunk):
                    if chunk.content and isinstance(chunk.content, str):
                        ai_buffer += chunk.content
                        yield {"type": "thinking_token", "content": chunk.content}

                    # Detect tool call being formed (streaming tool_call_chunks)
                    for tc in getattr(chunk, "tool_call_chunks", []) or []:
                        name = tc.get("name") or ""
                        if name and name not in seen_tools:
                            seen_tools.add(name)
                            has_tool_call = True
                            emoji = _TOOL_EMOJI.get(name, "🔧")
                            yield {"type": "status",
                                   "content": _TOOL_STATUS.get(name, f"Running {name}...")}
                            yield {"type": "thinking",
                                   "content": f"{emoji} **{name}**"}
                            # Signal UI to show a spinner while execute_dax runs
                            if name == "execute_dax":
                                yield {"type": "dax_executing"}

                    # Usage metadata arrives on the last chunk of a generation
                    usage = getattr(chunk, "usage_metadata", None)
                    if usage:
                        total_input_tokens += usage.get("input_tokens", 0)
                        total_output_tokens += usage.get("output_tokens", 0)
                    resp_meta = getattr(chunk, "response_metadata", {}) or {}
                    if resp_meta.get("model_name"):
                        current_model = resp_meta["model_name"]
                    # New AI generation begins — reset per-turn state
                    if resp_meta.get("finish_reason") or resp_meta.get("done"):
                        if not has_tool_call and ai_buffer.strip():
                            # This generation is the final answer
                            final_answer = ai_buffer
                        ai_buffer = ""
                        seen_tools = set()
                        has_tool_call = False

                # ── Tool result ──────────────────────────────────────
                elif isinstance(chunk, ToolMessage):
                    # Reset for the next AI generation turn
                    ai_buffer = ""
                    seen_tools = set()
                    has_tool_call = False

                    tool_name = getattr(chunk, "name", "")
                    content = chunk.content or ""

                    if tool_name == "execute_dax":
                        try:
                            result = json.loads(content)
                            rows = result.get("rows", [])
                            cols = result.get("columns", [])
                            dax = result.get("dax_executed", "")
                            status = result.get("status", "ok")
                            if rows and cols:
                                captured_df = pd.DataFrame(rows, columns=cols)
                                captured_dax = dax
                                yield {
                                    "type": "thinking",
                                    "content": f"✅ DAX returned **{len(rows)} rows**, {len(cols)} columns",
                                }
                                if not dax_emitted and captured_dax:
                                    yield {"type": "dax_ready", "dax_query": captured_dax}
                                    dax_emitted = True
                            elif status == "failed":
                                agent_error = result.get("last_error") or result.get("message")
                                yield {
                                    "type": "thinking",
                                    "content": f"❌ DAX failed — {str(agent_error)[:120]}",
                                }
                            elif status == "empty":
                                # Don't set agent_error — let the agent decide what to do next
                                yield {
                                    "type": "thinking",
                                    "content": f"⚠️ DAX returned 0 rows (filters may not match data range)",
                                }
                        except Exception:
                            if "failed" in content.lower():
                                agent_error = content

                    elif tool_name == "calculate_metric":
                        try:
                            result = json.loads(content)
                            captured_calc = result.get("formatted") or result.get("result")
                            yield {
                                "type": "thinking",
                                "content": f"🧮 Metric result: **{captured_calc}**",
                            }
                        except Exception:
                            pass

                    elif tool_name == "search_schema":
                        snippet = content[:120].replace("\n", " ") if content else ""
                        yield {
                            "type": "thinking",
                            "content": f"📄 Schema context: {snippet}{'…' if len(content) > 120 else ''}",
                        }

                    elif tool_name == "list_tables":
                        yield {
                            "type": "thinking",
                            "content": f"📋 Tables: {content[:120]}",
                        }

                    elif tool_name == "get_relationships":
                        yield {
                            "type": "thinking",
                            "content": "🔗 Relationships retrieved",
                        }

            # Capture any remaining buffered AI text as final answer
            if ai_buffer.strip() and not has_tool_call:
                final_answer = ai_buffer.strip()

            # ----------------------------------------------------------
            # Phase 2 — Auto-visualization
            # ----------------------------------------------------------
            visualization = None
            if captured_df is not None and not captured_df.empty:
                yield {"type": "status", "content": "Building chart..."}
                try:
                    chart_type = self._detect_chart_type(query)
                    visualization = self.visualizer.auto_visualize(
                        captured_df, chart_type=chart_type
                    )
                except Exception as viz_err:
                    print(f"[WARNING] Visualization failed: {viz_err}")

            # ----------------------------------------------------------
            # Phase 3 — Emit metadata (chart + data)
            # ----------------------------------------------------------
            yield {
                "type": "metadata",
                "dax_query": captured_dax,
                "data": captured_df,
                "visualization": visualization,
                "error": agent_error,
                "calculation_result": captured_calc,
            }

            # ----------------------------------------------------------
            # Phase 4 — Emit narrative text (word-by-word streaming)
            # ----------------------------------------------------------
            if final_answer:
                words = final_answer.split(" ")
                buffer = ""
                for i, word in enumerate(words):
                    buffer += ("" if i == 0 else " ") + word
                    # Flush every 3 words for a smooth stream feel
                    if (i + 1) % 3 == 0 or i == len(words) - 1:
                        yield {"type": "text", "content": buffer}
                        buffer = ""

            # ----------------------------------------------------------
            # Phase 5 — Emit token usage + cost
            # ----------------------------------------------------------
            total_tokens = total_input_tokens + total_output_tokens
            cost = _estimate_cost(current_model, total_input_tokens, total_output_tokens)
            yield {
                "type": "token_usage",
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": total_tokens,
                "cost_usd": cost,
                "model": current_model,
            }

            # ----------------------------------------------------------
            # Phase 6 — Persist to chat history
            # ----------------------------------------------------------
            if self.chat_history is not None and final_answer:
                try:
                    metadata = {}
                    if captured_dax:
                        metadata["dax_query"] = captured_dax
                    if captured_df is not None:
                        metadata["row_count"] = len(captured_df)
                    self.chat_history.add_message("current_session", "user", query)
                    self.chat_history.add_message(
                        "current_session", "assistant", final_answer, metadata=metadata
                    )
                except Exception as hist_err:
                    print(f"[WARNING] Chat history save failed: {hist_err}")

        except Exception as e:
            if self._handle_llm_error(e):
                # Rebuild agent with fallback and retry once
                self._rebuild_agent()
                yield {"type": "status", "content": "Switching to fallback LLM, retrying..."}
                yield from self.stream_response(query, previous_df=previous_df)
            else:
                yield {"type": "error", "content": f"Agent error: {str(e)}"}

    # ------------------------------------------------------------------
    # Sync interface (used by CLI)
    # ------------------------------------------------------------------

    def query(self, question: str) -> Dict[str, Any]:
        """
        Non-streaming query interface for CLI and programmatic use.

        Returns:
            {answer: str, dax_query: str | None, data: DataFrame | None,
             error: str | None}
        """
        result: Dict[str, Any] = {
            "answer": "",
            "dax_query": None,
            "data": None,
            "visualization": None,
            "error": None,
        }
        for chunk in self.stream_response(question):
            if chunk["type"] == "text":
                result["answer"] += chunk["content"]
            elif chunk["type"] == "metadata":
                result["dax_query"] = chunk.get("dax_query")
                result["data"] = chunk.get("data")
                result["visualization"] = chunk.get("visualization")
                result["error"] = chunk.get("error")
            elif chunk["type"] == "error":
                result["error"] = chunk["content"]
        return result

    # ------------------------------------------------------------------
    # Chart type detection from query keywords
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_chart_type(query: str) -> Optional[str]:
        q = query.lower()
        chart_map = {
            "pie":       ["pie", "donut", "share", "proportion"],
            "bar":       ["bar chart", "bar graph", "bar", "qtr", "quarter", "quarterly", "weekly"],
            "line":      ["line chart", "trend", "over time", "time series", "monthly", "yearly"],
            "scatter":   ["scatter", "correlation", "vs "],
            "histogram": ["histogram", "distribution"],
        }
        for ctype, keywords in chart_map.items():
            if any(kw in q for kw in keywords):
                return ctype
        return None
