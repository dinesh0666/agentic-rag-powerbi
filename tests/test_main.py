"""
Tests for PowerBI Agentic RAG.
Run: pytest tests/ -v
"""

import json
import os
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_sample_schema():
    return {
        "tables": [
            {
                "id": 1,
                "name": "Sales",
                "is_hidden": False,
                "columns": [
                    {"name": "OrderID", "data_type": "2", "is_hidden": False, "description": "", "format_string": ""},
                    {"name": "Amount", "data_type": "6", "is_hidden": False, "description": "Sales amount in USD", "format_string": "$#,0.00"},
                    {"name": "Category", "data_type": "10", "is_hidden": False, "description": "Product category", "format_string": ""},
                ],
                "measures": [
                    {"name": "Total Sales", "expression": "SUM(Sales[Amount])", "description": "Total sales", "format_string": "$#,0"},
                    {"name": "Sales Count", "expression": "COUNTROWS(Sales)", "description": "", "format_string": "#,0"},
                ],
            },
            {
                "id": 2,
                "name": "Calendar",
                "is_hidden": False,
                "columns": [
                    {"name": "Date", "data_type": "8", "is_hidden": False, "description": "Calendar date", "format_string": ""},
                    {"name": "Year", "data_type": "2", "is_hidden": False, "description": "", "format_string": ""},
                    {"name": "Month", "data_type": "2", "is_hidden": False, "description": "", "format_string": ""},
                ],
                "measures": [],
            },
        ],
        "relationships": [
            {
                "from_table": "Sales",
                "from_column": "Date",
                "to_table": "Calendar",
                "to_column": "Date",
                "is_active": True,
                "cross_filter": "1",
            }
        ],
    }


# ── Schema store tests ────────────────────────────────────────────────────────

class TestSchemaVectorStore:
    def _make_store(self, tmp_path):
        from src.knowledge.schema_store import SchemaVectorStore
        return SchemaVectorStore(
            workspace_id="test-ws",
            dataset_id="test-ds",
            chroma_path=str(tmp_path / "chroma"),
        )

    def test_index_from_schema(self, tmp_path):
        store = self._make_store(tmp_path)
        store._index_schema(make_sample_schema())

        assert store.is_ready
        summary = store.summary()
        assert summary["total_chunks"] > 0
        assert summary["by_type"]["table_summary"] == 2
        assert summary["by_type"]["column"] >= 5
        assert summary["by_type"]["measure"] == 2
        assert summary["by_type"]["relationship"] == 1

    def test_semantic_search(self, tmp_path):
        store = self._make_store(tmp_path)
        store._index_schema(make_sample_schema())

        results = store.search("monthly sales by category", k=5)
        assert len(results) > 0
        assert all("text" in r and "score" in r for r in results)

    def test_relationships_context(self, tmp_path):
        store = self._make_store(tmp_path)
        store._index_schema(make_sample_schema())
        ctx = store.get_relationships_context()
        assert "Sales" in ctx
        assert "Calendar" in ctx

    def test_measures_context(self, tmp_path):
        store = self._make_store(tmp_path)
        store._index_schema(make_sample_schema())
        ctx = store.get_measures_context("total revenue")
        assert "Total Sales" in ctx
        assert "SUM(Sales[Amount])" in ctx

    def test_refresh_no_change(self, tmp_path):
        """check_and_refresh returns False when nothing changed."""
        store = self._make_store(tmp_path)
        store._index_schema(make_sample_schema())
        store._last_check_ts = time.time()  # make throttle active

        mock_connector = MagicMock()
        mock_connector.get_dataset_refresh_info.return_value = {
            "last_refresh": "2025-01-01T00:00:00Z",
            "status": "Completed",
        }
        result = store.check_and_refresh(mock_connector)
        assert result is False


# ── Config manager tests ──────────────────────────────────────────────────────

class TestConfigManager:
    def test_load_config(self, tmp_path):
        from src.config.manager import ConfigManager

        cfg_content = """
client:
  name: Test
  domain: "test domain"
powerbi:
  workspace_id: "abc"
  dataset_id: "xyz"
"""
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(cfg_content)
        manager = ConfigManager(config_path=str(cfg_file))
        pbi = manager.get_powerbi_config()
        assert pbi.workspace_id == "abc"
        assert pbi.dataset_id == "xyz"

    def test_get_domain_context(self, tmp_path):
        from src.config.manager import ConfigManager

        cfg_content = """
client_name: Acme Corp
powerbi:
  workspace_id: "w"
  dataset_id: "d"
domain_context: "SaaS analytics"
"""
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(cfg_content)
        manager = ConfigManager(config_path=str(cfg_file))
        ctx = manager.get_domain_context()
        assert "Acme Corp" in ctx
        assert "SaaS analytics" in ctx


# ── Chat history tests ────────────────────────────────────────────────────────

class TestChatHistoryManager:
    def test_add_and_search(self, tmp_path):
        from src.storage.chat_history import ChatHistoryManager

        mgr = ChatHistoryManager(chroma_path=str(tmp_path / "chroma"))
        mgr.add_message("s1", "user", "What are the top products?")
        mgr.add_message("s1", "assistant", "The top products are A, B, C based on revenue.")

        results = mgr.search_similar_messages("best selling products")
        assert len(results) > 0
        assert results[0]["similarity_score"] > 0.1

    def test_session_isolation(self, tmp_path):
        from src.storage.chat_history import ChatHistoryManager

        mgr = ChatHistoryManager(chroma_path=str(tmp_path / "chroma"))
        mgr.add_message("session_a", "user", "Hello from A")
        mgr.add_message("session_b", "user", "Hello from B")

        msgs = mgr.get_session_messages("session_a")
        assert all(m["session_id"] == "session_a" for m in msgs)

    def test_clear_session(self, tmp_path):
        from src.storage.chat_history import ChatHistoryManager

        mgr = ChatHistoryManager(chroma_path=str(tmp_path / "chroma"))
        mgr.add_message("sess", "user", "Hello")
        assert len(mgr.get_session_messages("sess")) == 1
        mgr.clear_session("sess")
        assert len(mgr.get_session_messages("sess")) == 0


# ── PowerBI connector (mocked) ────────────────────────────────────────────────

class TestPowerBIConnector:
    @patch("src.connectors.powerbi.msal.ConfidentialClientApplication")
    @patch.dict(os.environ, {
        "AZURE_TENANT_ID": "tenant",
        "AZURE_CLIENT_ID": "client",
        "AZURE_CLIENT_SECRET": "secret",
        "POWERBI_WORKSPACE_ID": "workspace",
        "POWERBI_DATASET_ID": "dataset",
    })
    def test_init(self, mock_msal):
        from src.connectors.powerbi import PowerBIConnector
        c = PowerBIConnector()
        assert c.workspace_id == "workspace"
        assert c.dataset_id == "dataset"

    @patch("src.connectors.powerbi.msal.ConfidentialClientApplication")
    @patch("src.connectors.powerbi.requests.post")
    @patch.dict(os.environ, {
        "AZURE_TENANT_ID": "ten", "AZURE_CLIENT_ID": "cli",
        "AZURE_CLIENT_SECRET": "sec", "POWERBI_WORKSPACE_ID": "ws",
        "POWERBI_DATASET_ID": "ds",
    })
    def test_execute_dax_parses_response(self, mock_post, mock_msal):
        from src.connectors.powerbi import PowerBIConnector

        # Mock token
        mock_msal.return_value.acquire_token_for_client.return_value = {
            "access_token": "tok", "expires_in": 3600
        }
        # Mock DAX response
        mock_post.return_value.json.return_value = {
            "results": [{"tables": [{"rows": [
                {"[Year]": 2023, "[Total Sales]": 100000},
                {"[Year]": 2024, "[Total Sales]": 120000},
            ]}]}]
        }
        mock_post.return_value.raise_for_status = MagicMock()

        c = PowerBIConnector()
        df = c.execute_dax("EVALUATE SUMMARIZECOLUMNS(...)")
        assert len(df) == 2
        assert "Year" in df.columns
        assert "Total Sales" in df.columns
