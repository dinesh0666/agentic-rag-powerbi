"""
LangChain tools for the PowerBI ReAct agentic RAG orchestrator.

Tool set:
  search_schema       — semantic search over embedded DMV schema chunks
  list_tables         — list visible tables in the semantic model  
  execute_dax         — run DAX query with self-correction loop (up to 3 retries)
  search_past_queries — episodic memory search over chat history
  get_relationships   — return all relationships for RELATED / USERELATIONSHIP hints

Note: business KPI calculations are not defined in YAML here because Power BI
semantic models already expose measures with their full DAX expressions via
the $SYSTEM.TMSCHEMA_MEASURES DMV query. The agent discovers and reuses them
directly through execute_dax.

The LLM (ReAct agent) decides which tools to call and in what order —
no hard-coded pipeline.
"""

import json
import re
from typing import Any

from langchain_core.tools import tool


def build_tools(
    pbi_connector,
    schema_store,
    chat_history=None,
    llm=None,
):
    """
    Build all agent tools with dependencies injected via closure.

    Args:
        pbi_connector: PowerBIConnector instance
        schema_store:  SchemaVectorStore instance
        chat_history:  ChatHistoryManager (optional)
        llm:           LLM used for DAX self-correction

    Returns:
        List of langchain Tool objects
    """

    # ------------------------------------------------------------------
    # Tool 1 — Schema search (the RAG step)
    # ------------------------------------------------------------------

    @tool
    def search_schema(query: str) -> str:
        """
        Search the schema knowledge base for specific tables, columns, measures,
        or relationships NOT already visible in the system prompt.

        Call this ONLY when the pre-loaded schema context is missing a specific
        column or measure you need. For most queries the system prompt already
        contains the relevant schema — go straight to execute_dax instead.

        Args:
            query: Natural-language description of the data needed
                   e.g. "customer churn date column"
        """
        if not schema_store.is_ready:
            # Don't say "not indexed" — that triggers an agent loop.
            # Return the best static info we have so the agent can still act.
            return (
                "Schema search unavailable right now. "
                "Use the table and column names already present in the system prompt to write DAX."
            )

        # NOTE: do NOT call check_and_refresh here — it makes a REST API
        # call on every invocation and causes multi-second delays.
        return schema_store.get_relevant_schema_context(query, k=8)

    # ------------------------------------------------------------------
    # Tool 2 — List all visible tables
    # ------------------------------------------------------------------

    @tool
    def list_tables() -> str:
        """
        List all visible tables in the Power BI semantic model.

        Use when you're unsure which tables exist or when search_schema
        doesn't return useful results.
        """
        try:
            tables = pbi_connector.get_tables()
            visible = [t for t in tables if not t.get("is_hidden")]
            if not visible:
                return "No visible tables found in the dataset."
            lines = ["Available tables in the semantic model:"]
            for t in visible:
                lines.append(f"  - {t['name']}")
            return "\n".join(lines)
        except Exception as e:
            return f"Error listing tables: {e}"

    # ------------------------------------------------------------------
    # Tool 3 — Execute DAX (with self-correction loop)
    # ------------------------------------------------------------------

    @tool
    def execute_dax(dax_query: str) -> str:
        """
        Execute a DAX query against the Power BI dataset and return results as JSON.

        Write DAX using fully qualified column references: Table[Column].
        Use EVALUATE to wrap table expressions. For scalar results use
        EVALUATE ROW("Result", <expression>).

        If the query fails the tool auto-corrects up to 3 times using the LLM.
        Always search_schema first to confirm column and table names.

        Args:
            dax_query: Valid DAX EVALUATE statement.
                       Example: EVALUATE SUMMARIZECOLUMNS(
                           Sales[Category],
                           "Total Sales", SUM(Sales[Amount])
                       )
        """
        # Strip markdown code fences
        dax_query = re.sub(r"^```(?:dax)?\s*", "", dax_query.strip(), flags=re.I)
        dax_query = re.sub(r"\s*```$", "", dax_query).strip()

        last_error: Any = None
        empty_attempts: int = 0
        for attempt in range(3):
            try:
                df = pbi_connector.execute_dax(dax_query)
                if df is None or df.empty:
                    empty_attempts += 1
                    if empty_attempts <= 2 and llm is not None:
                        # Ask LLM to broaden the query — common cause is an
                        # overly restrictive date/year filter not matching data.
                        schema_hint = schema_store.get_relevant_schema_context(dax_query, k=4) if schema_store.is_ready else ""
                        fix_prompt = (
                            f"The following DAX query executed successfully but returned 0 rows:\n\n"
                            f"```dax\n{dax_query}\n```\n\n"
                            f"Common causes:\n"
                            f"- A year/date filter (e.g. YEAR([Date])=2025) that doesn't match the actual data range\n"
                            f"- A text filter that doesn't exactly match values in the column\n"
                            f"- Using TODAY() or NOW() when the data is historical\n\n"
                            f"Schema context:\n{schema_hint}\n\n"
                            f"Rewrite the DAX to remove overly restrictive filters and return results.\n"
                            f"If a date filter is needed, use a broader range or remove it entirely.\n"
                            f"Rules: fully qualified Table[Column] refs, start with EVALUATE.\n"
                            f"Return ONLY the corrected DAX, no explanation."
                        )
                        try:
                            fix_response = llm.invoke(fix_prompt)
                            fixed = (
                                fix_response.content
                                if hasattr(fix_response, "content")
                                else str(fix_response)
                            )
                            fixed = re.sub(r"^```(?:dax)?\s*", "", fixed, flags=re.I)
                            fixed = re.sub(r"\s*```$", "", fixed).strip()
                            if fixed and fixed != dax_query:
                                dax_query = fixed
                                continue
                        except Exception:
                            pass
                    return json.dumps(
                        {"status": "empty", "message": "Query returned no results after broadening filters.", "dax_executed": dax_query}
                    )
                result = {
                    "columns": df.columns.tolist(),
                    "rows": df.head(500).to_dict(orient="records"),
                    "row_count": len(df),
                    "dax_executed": dax_query,
                }
                return json.dumps(result, default=str)

            except Exception as e:
                last_error = str(e)
                if attempt < 2 and llm is not None:
                    # Ask LLM to self-correct the DAX
                    schema_hint = schema_store.get_relevant_schema_context(dax_query, k=4) if schema_store.is_ready else ""
                    fix_prompt = (
                        f"The following DAX query failed:\n\n```dax\n{dax_query}\n```\n\n"
                        f"Error: {last_error}\n\n"
                        f"Schema context:\n{schema_hint}\n\n"
                        f"Rewrite the DAX to fix the error. Rules:\n"
                        f"1. Use fully qualified Table[Column] references\n"
                        f"2. Start with EVALUATE\n"
                        f"3. Return ONLY the corrected DAX, no explanation."
                    )
                    try:
                        fix_response = llm.invoke(fix_prompt)
                        fixed = (
                            fix_response.content
                            if hasattr(fix_response, "content")
                            else str(fix_response)
                        )
                        fixed = re.sub(r"^```(?:dax)?\s*", "", fixed, flags=re.I)
                        fixed = re.sub(r"\s*```$", "", fixed).strip()
                        if fixed:
                            dax_query = fixed
                            continue
                    except Exception:
                        pass
                break

        return json.dumps(
            {
                "status": "failed",
                "message": "DAX execution failed after 3 internal retry attempts. Do NOT call execute_dax again — report to the user that the query could not be completed.",
                "last_error": last_error,
                "last_dax": dax_query,
            }
        )

    # ------------------------------------------------------------------
    # Tool 4 — Search past queries (episodic memory)
    # ------------------------------------------------------------------

    @tool
    def search_past_queries(query: str) -> str:
        """
        Search conversation history for similar past questions and DAX queries.

        Useful for reusing proven DAX patterns, understanding past analysis,
        or avoiding duplicate work.

        Args:
            query: Natural-language description of what you're looking for
        """
        if chat_history is None:
            return "Chat history not available."
        try:
            similar = chat_history.search_similar_messages(query, limit=5)
            if not similar:
                return "No similar past queries found."
            results = []
            for msg in similar:
                content = msg.get("content", "")
                role = msg.get("role", "")
                score = msg.get("similarity_score", 0)
                if "EVALUATE" in content.upper() or role == "user":
                    results.append(f"[sim={score:.2f}] [{role}]: {content[:500]}")
            return "\n\n".join(results) if results else "No relevant past queries found."
        except Exception as e:
            return f"Error searching past queries: {e}"

    # ------------------------------------------------------------------
    # Tool 5 — Get all relationships
    # ------------------------------------------------------------------

    @tool
    def get_relationships() -> str:
        """
        Get all relationships between tables in the semantic model.

        Critical for writing correct DAX that uses RELATED(), RELATEDTABLE(),
        or USERELATIONSHIP(). Shows which columns are foreign keys and how
        tables are connected.
        """
        if schema_store.is_ready:
            ctx = schema_store.get_relationships_context()
            if ctx:
                return ctx

        # Fallback: fetch live from connector
        try:
            rels = pbi_connector.get_relationships()
            if not rels:
                return "No relationships defined in this semantic model."
            lines = ["Table relationships:"]
            for r in rels:
                status = "active" if r.get("is_active") else "INACTIVE"
                lines.append(
                    f"  [{status}] {r['from_table']}[{r['from_column']}] "
                    f"→ {r['to_table']}[{r['to_column']}]"
                )
            return "\n".join(lines)
        except Exception as e:
            return f"Error fetching relationships: {e}"

    return [
        search_schema,
        list_tables,
        execute_dax,
        search_past_queries,
        get_relationships,
    ]
