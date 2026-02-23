"""
PowerBI Agentic RAG — Programmatic Usage Examples

Demonstrates: connector, schema store, agent queries, refresh detection.
"""

from dotenv import load_dotenv
load_dotenv()


def example_connector():
    """Low-level connector usage (DMV schema discovery)."""
    from src.connectors import PowerBIConnector

    print("\n=== Connector: DMV Schema Discovery ===")
    c = PowerBIConnector()

    # Tables
    tables = c.get_tables()
    print(f"Tables ({len(tables)}):")
    for t in tables[:5]:
        print(f"  {'[hidden]' if t['is_hidden'] else ''} {t['name']}")

    # Measures (with DAX expressions)
    measures = c.get_measures()
    print(f"\nMeasures ({len(measures)}):")
    for m in measures[:5]:
        print(f"  [{m['name']}] = {m['expression'][:80]}...")

    # Relationships
    rels = c.get_relationships()
    print(f"\nRelationships ({len(rels)}):")
    for r in rels[:5]:
        status = "✓" if r["is_active"] else "✗"
        print(f"  {status} {r['from_table']}[{r['from_column']}] → {r['to_table']}[{r['to_column']}]")

    # Dataset refresh info
    info = c.get_dataset_refresh_info()
    print(f"\nDataset last refresh: {info.get('last_refresh')} ({info.get('status')})")


def example_schema_store():
    """Schema indexing + semantic search."""
    from src.connectors import PowerBIConnector
    from src.knowledge import SchemaVectorStore

    print("\n=== Schema Store: Embedding + Search ===")
    c = PowerBIConnector()
    store = SchemaVectorStore()

    # One-time index (or refresh if dataset was updated)
    store.index_from_connector(c)
    print(f"\nIndex summary: {store.summary()}")

    # Semantic search
    queries = [
        "monthly revenue by product category",
        "customer churn rate",
        "table relationships for joining sales to products",
    ]
    for q in queries:
        print(f"\nQuery: '{q}'")
        ctx = store.get_relevant_schema_context(q, k=4)
        print(ctx[:500])


def example_dax_execution():
    """Direct DAX query execution."""
    from src.connectors import PowerBIConnector

    print("\n=== DAX Execution ===")
    c = PowerBIConnector()

    # Sample DAX — adjust table/column names to match your dataset
    dax = """
EVALUATE
SUMMARIZECOLUMNS(
    'Calendar'[Year],
    "Total Sales", SUM(Sales[Amount])
)
ORDER BY 'Calendar'[Year]
"""
    df = c.execute_dax(dax)
    print(df.to_string(index=False))


def example_agent_query():
    """Full agentic RAG query."""
    from src.agents import PowerBIAgenticRAG
    from src.config import ConfigManager
    from src.connectors import PowerBIConnector

    print("\n=== Agent Query ===")
    config = ConfigManager()
    connector = PowerBIConnector()
    agent = PowerBIAgenticRAG(config_manager=config, pbi_connector=connector)

    questions = [
        "What were the top 5 products by revenue last quarter?",
        "Show me the monthly trend in gross margin for this year.",
    ]
    for q in questions:
        print(f"\nQ: {q}")
        result = agent.query(q)
        print(f"A: {result['answer']}")
        if result.get("dax_query"):
            print(f"DAX: {result['dax_query'][:200]}...")
        if result.get("data") is not None and not result["data"].empty:
            print(f"Data ({len(result['data'])} rows):")
            print(result["data"].head(5).to_string(index=False))


def example_refresh_detection():
    """Demonstrate schema auto-refresh on dataset update."""
    from src.connectors import PowerBIConnector
    from src.knowledge import SchemaVectorStore

    print("\n=== Refresh Detection ===")
    c = PowerBIConnector()
    store = SchemaVectorStore(refresh_check_interval_s=0)  # no throttle for demo

    store.index_from_connector(c)
    print(f"Initial: {store.summary()}")

    # Simulate time passing — check_and_refresh polls the API
    refreshed = store.check_and_refresh(c)
    print(f"Refresh triggered: {refreshed}")
    print(f"After check: {store.summary()}")


if __name__ == "__main__":
    import sys
    examples = {
        "connector": example_connector,
        "schema": example_schema_store,
        "dax": example_dax_execution,
        "agent": example_agent_query,
        "refresh": example_refresh_detection,
    }

    if len(sys.argv) > 1 and sys.argv[1] in examples:
        examples[sys.argv[1]]()
    else:
        print(f"Usage: python examples.py [{' | '.join(examples)}]")
        print("\nRunning all examples...")
        for name, fn in examples.items():
            try:
                fn()
            except Exception as e:
                print(f"[{name}] Error: {e}")
