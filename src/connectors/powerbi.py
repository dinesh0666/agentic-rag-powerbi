"""
PowerBI REST API connector with DMV-based schema discovery.

Authentication modes (auto-detected from environment):
  1. Service principal (client-credentials) — requires the dataset to be in
     a shared workspace where the SP has been added as Member.
     Env vars: AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET

  2. User-delegated (ROPC — username + password) — works with personal
     "My workspace" and any workspace the user has access to.  Use this
     for local development and testing.
     Env vars: AZURE_TENANT_ID, AZURE_CLIENT_ID, POWERBI_USERNAME, POWERBI_PASSWORD
     Note: the Azure AD app must have the "Allow public client flows" toggle
     enabled and Power BI delegated permissions (Dataset.Read.All).

Schema discovery: DAX DMV queries via executeQueries endpoint — no .NET / XMLA.
For "My workspace", workspace_id can be left blank; the connector uses the
root /datasets/{id} endpoint automatically.
"""

import os
import time
from typing import Any, Dict, List, Optional

import msal
import pandas as pd
import requests


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

POWERBI_API_BASE = "https://api.powerbi.com/v1.0/myorg"
POWERBI_SCOPE = ["https://analysis.windows.net/powerbi/api/.default"]

# DAX queries for schema discovery.
# COLUMNSTATISTICS() works on all Power BI capacities (shared, Premium, Fabric).
# INFO.*() functions only work on Premium/Fabric — we try them and fall back gracefully.
_DAX_COLUMN_STATS = "EVALUATE COLUMNSTATISTICS()"
_DAX_MEASURES = "EVALUATE INFO.MEASURES()"
_DAX_RELATIONSHIPS = "EVALUATE INFO.RELATIONSHIPS()"
_DAX_COLUMNS_INFO = "EVALUATE INFO.COLUMNS()"


def _infer_dtype(row: Dict) -> str:
    """Infer a human-readable data type from a COLUMNSTATISTICS row.
    execute_dax strips brackets: "[Max Length]" → "Max Length", "[Min]" → "Min".
    Numeric/date columns have Max Length == NaN; text columns have a float value.
    """
    import math
    max_len = row.get("Max Length") if "Max Length" in row else row.get("[Max Length]")
    minimum = row.get("Min") if "Min" in row else row.get("[Min]")

    # NaN (pandas float NaN for missing numeric) means it's NOT a text column
    try:
        if max_len is not None and not math.isnan(float(max_len)):
            return "text"
    except (TypeError, ValueError):
        pass  # max_len is None or non-numeric → not text

    if minimum is None:
        return "unknown"
    if isinstance(minimum, str) and "T" in minimum and ":" in minimum:
        return "datetime"
    try:
        float(minimum)
        return "numeric"
    except (TypeError, ValueError):
        return "text"


class PowerBIConnector:
    """
    Connector for Power BI REST API with DMV-based schema introspection.

    Auth mode is selected automatically:
      - If POWERBI_USERNAME + POWERBI_PASSWORD are set → ROPC (user-delegated)
      - Otherwise → service principal (client-credentials)

    My workspace: leave workspace_id blank — the connector routes to
    /datasets/{id}/executeQueries (no groups/ prefix).
    """

    def __init__(
        self,
        tenant_id: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        workspace_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ):
        self.tenant_id = tenant_id or os.getenv("AZURE_TENANT_ID")
        self.client_id = client_id or os.getenv("AZURE_CLIENT_ID")
        self.client_secret = client_secret or os.getenv("AZURE_CLIENT_SECRET")
        self.workspace_id = workspace_id or os.getenv("POWERBI_WORKSPACE_ID") or ""
        self.dataset_id = dataset_id or os.getenv("POWERBI_DATASET_ID")
        self.username = username or os.getenv("POWERBI_USERNAME")
        self.password = password or os.getenv("POWERBI_PASSWORD")

        # Determine auth mode
        self._use_ropc = bool(self.username and self.password)

        self._token: Optional[str] = None
        self._token_expiry: float = 0.0
        self._msal_app = None

        self._validate_config()
        self._init_msal()

    # ------------------------------------------------------------------
    # Auth helpers
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        required = {
            "AZURE_TENANT_ID": self.tenant_id,
            "AZURE_CLIENT_ID": self.client_id,
            "POWERBI_DATASET_ID": self.dataset_id,
        }
        if self._use_ropc:
            required["POWERBI_USERNAME"] = self.username
            required["POWERBI_PASSWORD"] = self.password
        else:
            required["AZURE_CLIENT_SECRET"] = self.client_secret

        missing = [k for k, v in required.items() if not v]
        if missing:
            raise EnvironmentError(
                f"Missing required configuration: {', '.join(missing)}\n"
                "Set these in your .env file or environment variables."
            )

        auth_mode = "ROPC (user)" if self._use_ropc else "service principal"
        ws_label = self.workspace_id or "My workspace"
        print(f"[PBI] Auth mode: {auth_mode} | Workspace: {ws_label} | Dataset: {self.dataset_id}")

    def _init_msal(self) -> None:
        authority = f"https://login.microsoftonline.com/{self.tenant_id}"
        if self._use_ropc:
            # PublicClientApplication for user-delegated (ROPC) flow
            self._msal_app = msal.PublicClientApplication(
                client_id=self.client_id,
                authority=authority,
            )
        else:
            # ConfidentialClientApplication for service principal
            self._msal_app = msal.ConfidentialClientApplication(
                client_id=self.client_id,
                client_credential=self.client_secret,
                authority=authority,
            )

    def _get_access_token(self) -> str:
        """Return a valid bearer token, refreshing if within 60 s of expiry."""
        if self._token and time.time() < self._token_expiry - 60:
            return self._token

        if self._use_ropc:
            scopes = ["https://analysis.windows.net/powerbi/api/Dataset.Read.All"]
            result = self._msal_app.acquire_token_by_username_password(
                username=self.username,
                password=self.password,
                scopes=scopes,
            )
        else:
            result = self._msal_app.acquire_token_for_client(scopes=POWERBI_SCOPE)

        if "access_token" not in result:
            error = result.get("error_description", result.get("error", "unknown"))
            raise RuntimeError(f"MSAL token acquisition failed: {error}")

        self._token = result["access_token"]
        self._token_expiry = time.time() + result.get("expires_in", 3600)
        return self._token

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._get_access_token()}",
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    # Generic REST helper
    # ------------------------------------------------------------------

    def _get(self, path: str) -> Dict:
        url = f"{POWERBI_API_BASE}/{path}"
        resp = requests.get(url, headers=self._headers(), timeout=30)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, payload: Dict) -> Dict:
        url = f"{POWERBI_API_BASE}/{path}"
        resp = requests.post(url, headers=self._headers(), json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # DAX execution (used for both DMV metadata and real data queries)
    # ------------------------------------------------------------------

    def _dataset_path(self, suffix: str = "") -> str:
        """Build the correct API path — handles My workspace (no groups/ prefix)."""
        if self.workspace_id:
            return f"groups/{self.workspace_id}/datasets/{self.dataset_id}{suffix}"
        return f"datasets/{self.dataset_id}{suffix}"

    def execute_dax(self, dax_query: str) -> pd.DataFrame:
        """
        Execute a DAX query (data or DMV) via the REST executeQueries endpoint.

        Args:
            dax_query: Valid DAX EVALUATE statement or DAX DMV query.

        Returns:
            pandas DataFrame with query results.
        """
        import re
        # Strip markdown code fences if the LLM wraps in ```dax ... ```
        dax_query = re.sub(r"^```(?:dax)?\s*", "", dax_query.strip(), flags=re.I)
        dax_query = re.sub(r"\s*```$", "", dax_query).strip()

        path = self._dataset_path("/executeQueries")
        payload = {
            "queries": [{"query": dax_query}],
            "serializerSettings": {"includeNulls": True},
        }
        data = self._post(path, payload)

        # Parse the nested response structure
        try:
            results = data["results"][0]["tables"][0]["rows"]
            if not results:
                return pd.DataFrame()
            # Column names come back as "[TableName].[ColumnName]" or "[Measure]"
            # Strip the outer brackets for cleaner column names
            df = pd.DataFrame(results)
            df.columns = [
                col.split("].[")[-1].rstrip("]").lstrip("[") if "].[" in col
                else col.strip("[]")
                for col in df.columns
            ]
            return df
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected DAX response structure: {e}\nResponse: {data}")

    # ------------------------------------------------------------------
    # Schema discovery (works on all Power BI capacities)
    # ------------------------------------------------------------------

    def _try_dax(self, query: str) -> Optional[pd.DataFrame]:
        """Execute a DAX query, returning None on error (no raise)."""
        try:
            return self.execute_dax(query)
        except Exception:
            return None

    def _schema_from_column_stats(self) -> Dict[str, Any]:
        """
        Discover tables + columns using EVALUATE COLUMNSTATISTICS().
        Works on all Power BI capacities (shared, Premium, Fabric).
        execute_dax strips brackets from column names: "[Table Name]" → "Table Name"
        Returns: {table_name: {"columns": [...], "measures": []}}
        """
        import math

        def _clean(v):
            """Convert NaN/None to None for clean storage."""
            try:
                if v is None or math.isnan(float(v)):
                    return None
            except (TypeError, ValueError):
                pass
            return v

        df = self.execute_dax(_DAX_COLUMN_STATS)
        tables: Dict[str, Dict] = {}
        for _, row in df.iterrows():
            row = dict(row)
            tname = row.get("Table Name") or row.get("[Table Name]") or ""
            cname = row.get("Column Name") or row.get("[Column Name]") or ""
            if not tname or not cname:
                continue
            if tname not in tables:
                tables[tname] = {"columns": [], "measures": []}
            tables[tname]["columns"].append({
                "name": cname,
                "data_type": _infer_dtype(row),
                "is_hidden": False,
                "description": "",
                "cardinality": _clean(row.get("Cardinality") or row.get("[Cardinality]")),
                "sample_min": _clean(row.get("Min") or row.get("[Min]")),
                "sample_max": _clean(row.get("Max") or row.get("[Max]")),
            })
        return tables

    def _try_measures_info(self, tables_schema: Dict[str, Dict]) -> None:
        """Try INFO.MEASURES() (Premium/Fabric only). Adds measures in-place."""
        df = self._try_dax(_DAX_MEASURES)
        if df is None or df.empty:
            return
        # INFO.MEASURES columns: Table, Name, Expression, Description, ...
        for _, row in df.iterrows():
            row = dict(row)
            tname = (row.get("TableID") or row.get("Table") or "").strip()
            mname = (row.get("Name") or "").strip()
            expr = (row.get("Expression") or "").strip()
            if not mname:
                continue
            # Match table by name if TableID is a string name
            matched_table = tname if tname in tables_schema else next(
                (t for t in tables_schema if t.lower() == tname.lower()), None
            )
            if matched_table:
                tables_schema[matched_table]["measures"].append({
                    "name": mname,
                    "expression": expr[:500],
                    "description": (row.get("Description") or "").strip(),
                })

    def _try_relationships_info(self) -> List[Dict[str, Any]]:
        """Try INFO.RELATIONSHIPS() (Premium/Fabric only). Returns [] on failure."""
        df = self._try_dax(_DAX_RELATIONSHIPS)
        if df is None or df.empty:
            return []

        # Also try to get column names for ID resolution
        col_df = self._try_dax(_DAX_COLUMNS_INFO)
        col_lookup: Dict[Any, Dict] = {}
        if col_df is not None and not col_df.empty:
            for _, row in col_df.iterrows():
                row = dict(row)
                cid = row.get("ID") or row.get("id")
                col_lookup[cid] = {
                    "table": row.get("TableID") or row.get("Table", ""),
                    "name": row.get("Name") or row.get("name", ""),
                }

        rels = []
        for _, row in df.iterrows():
            row = dict(row)
            from_col_id = row.get("FromColumnID")
            to_col_id = row.get("ToColumnID")
            from_info = col_lookup.get(from_col_id, {})
            to_info = col_lookup.get(to_col_id, {})
            rels.append({
                "from_table": row.get("FromTableID", from_info.get("table", "")),
                "from_column": from_info.get("name", str(from_col_id)),
                "to_table": row.get("ToTableID", to_info.get("table", "")),
                "to_column": to_info.get("name", str(to_col_id)),
                "is_active": bool(row.get("IsActive", True)),
                "cross_filter": str(row.get("CrossFilteringBehavior", "")),
            })
        return rels

    def get_full_schema(self) -> Dict[str, Any]:
        """
        Retrieve the complete semantic model schema.

        Strategy (works on ALL capacity tiers):
          1. EVALUATE COLUMNSTATISTICS()  → all tables + columns
          2. EVALUATE INFO.MEASURES()     → DAX measures (Premium/Fabric; silently skipped on shared)
          3. EVALUATE INFO.RELATIONSHIPS()→ relationships (Premium/Fabric; silently skipped on shared)

        Returns:
            {
              "tables": [
                  {"name": str, "is_hidden": bool, "columns": [...], "measures": [...]}
              ],
              "relationships": [...],
            }
        """
        print("[PBI] Discovering schema via COLUMNSTATISTICS()...")
        tables_schema = self._schema_from_column_stats()

        print(f"[PBI] Found {len(tables_schema)} tables. Trying INFO.MEASURES()...")
        self._try_measures_info(tables_schema)

        print("[PBI] Trying INFO.RELATIONSHIPS()...")
        relationships = self._try_relationships_info()

        enriched_tables = [
            {
                "name": tname,
                "is_hidden": False,
                "columns": tdata["columns"],
                "measures": tdata["measures"],
            }
            for tname, tdata in tables_schema.items()
        ]

        total_cols = sum(len(t["columns"]) for t in enriched_tables)
        total_measures = sum(len(t["measures"]) for t in enriched_tables)
        print(
            f"[PBI] Schema ready: {len(enriched_tables)} tables, "
            f"{total_cols} columns, {total_measures} measures, "
            f"{len(relationships)} relationships"
        )
        return {"tables": enriched_tables, "relationships": relationships}

    def get_tables(self) -> List[Dict[str, Any]]:
        """Convenience: return just table stubs (name + is_hidden)."""
        schema = self.get_full_schema()
        return [{"name": t["name"], "is_hidden": t["is_hidden"]} for t in schema["tables"]]

    # ------------------------------------------------------------------
    # Dataset refresh timestamp (used by schema_store for cache invalidation)
    # ------------------------------------------------------------------

    def get_dataset_refresh_info(self) -> Dict[str, Any]:
        """
        Get the last refresh timestamp for the dataset.
        Used by SchemaVectorStore to detect when to re-embed schema.

        Returns:
            {last_refresh: ISO str or None, status: str}
        """
        try:
            data = self._get(self._dataset_path("/refreshes?$top=1"))
            refreshes = data.get("value", [])
            if not refreshes:
                return {"last_refresh": None, "status": "no_refresh_history"}
            latest = refreshes[0]
            return {
                "last_refresh": latest.get("endTime") or latest.get("startTime"),
                "status": latest.get("status", "unknown"),
            }
        except Exception as e:
            return {"last_refresh": None, "status": f"error: {e}"}

    def get_dataset_info(self) -> Dict[str, Any]:
        """Get basic dataset metadata (name, configured-by, etc.)."""
        try:
            data = self._get(self._dataset_path())
            return {
                "name": data.get("name", ""),
                "configured_by": data.get("configuredBy", ""),
                "is_refreshable": data.get("isRefreshable", False),
                "web_url": data.get("webUrl", ""),
            }
        except Exception as e:
            return {"name": "unknown", "error": str(e)}

    # ------------------------------------------------------------------
    # Workspace helpers
    # ------------------------------------------------------------------

    def list_workspaces(self) -> List[Dict[str, str]]:
        """List all workspaces the service principal has access to."""
        data = self._get("groups")
        return [
            {"id": g["id"], "name": g["name"]}
            for g in data.get("value", [])
        ]

    def list_datasets(self, workspace_id: Optional[str] = None) -> List[Dict[str, str]]:
        """List all datasets in a workspace."""
        wid = workspace_id or self.workspace_id
        data = self._get(f"groups/{wid}/datasets")
        return [
            {"id": d["id"], "name": d["name"]}
            for d in data.get("value", [])
        ]
