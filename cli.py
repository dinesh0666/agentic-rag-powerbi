"""
PowerBI Agentic RAG — Command-Line Interface

Usage:
  python cli.py                         # interactive REPL
  python cli.py "What are top products?"  # single question
  python cli.py --schema                # print schema summary
"""

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def build_agent():
    from src.agents import PowerBIAgenticRAG
    from src.config import ConfigManager
    from src.connectors import PowerBIConnector
    from src.storage import ChatHistoryManager

    print("[CLI] Initialising — connecting to Power BI and indexing schema...")
    config_manager = ConfigManager()
    pbi_connector = PowerBIConnector(
        workspace_id=config_manager.get_powerbi_config().workspace_id or None,
        dataset_id=config_manager.get_powerbi_config().dataset_id or None,
    )
    chat_history = ChatHistoryManager()
    agent = PowerBIAgenticRAG(
        config_manager=config_manager,
        pbi_connector=pbi_connector,
        chat_history=chat_history,
    )
    return agent


def run_query(agent, question: str) -> None:
    print(f"\n[Q] {question}")
    print("-" * 60)

    result = agent.query(question)

    if result.get("dax_query"):
        print(f"[DAX]\n{result['dax_query']}\n")

    if result.get("data") is not None and not result["data"].empty:
        df = result["data"]
        print(f"[Data] {len(df)} rows:")
        print(df.to_string(index=False, max_rows=20))
        print()

    if result.get("error"):
        print(f"[Error] {result['error']}")

    if result.get("answer"):
        print(f"[Answer]\n{result['answer']}")

    print("-" * 60)


def interactive_repl(agent) -> None:
    print("\n📊 PowerBI Agentic RAG — Interactive Mode")
    print("Type 'exit' or 'quit' to stop. Type 'schema' to see schema summary.\n")

    session_id = agent.chat_history.create_session() if agent.chat_history else "cli"

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("Bye!")
            break
        if question.lower() == "schema":
            summary = agent.schema_store.summary()
            print(f"\nSchema index: {summary}\n")
            continue

        run_query(agent, question)


def main() -> None:
    parser = argparse.ArgumentParser(description="PowerBI Agentic RAG CLI")
    parser.add_argument("question", nargs="?", help="Question to ask (optional — if omitted enters REPL)")
    parser.add_argument("--schema", action="store_true", help="Print schema summary and exit")
    parser.add_argument("--config", help="Path to YAML config file")
    args = parser.parse_args()

    if args.config:
        import os
        os.environ["CONFIG_PATH"] = args.config

    try:
        agent = build_agent()
    except Exception as e:
        print(f"[ERROR] Failed to initialise: {e}")
        sys.exit(1)

    if args.schema:
        summary = agent.schema_store.summary()
        print("Schema index summary:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        return

    if args.question:
        run_query(agent, args.question)
    else:
        interactive_repl(agent)


if __name__ == "__main__":
    main()
