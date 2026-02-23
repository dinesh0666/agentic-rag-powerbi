"""
Schema Vector Store for Power BI semantic model metadata.

Backend: PostgreSQL + pgvector

Strategy:
  1. On startup, run DMV queries once to retrieve the complete schema
     (tables, columns, measures, relationships) from the Power BI dataset.
  2. Embed every chunk using sentence-transformers and upsert into a
     PostgreSQL table with a pgvector column.
  3. On every user query, cosine similarity search via pgvector returns
     the top-k chunks which are injected into the LLM prompt.
  4. Periodically re-index when the dataset refresh timestamp changes.

Schema:
  schema_chunks  — one row per embedded chunk; dataset_key isolates datasets
  schema_meta    — one row per dataset; tracks last_refresh timestamp

Multi-dataset: dataset_key = "{workspace_id}__{dataset_id}" — fully isolated,
same DB, different rows. Restarts skip re-embedding when last_refresh unchanged.
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np
import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

# Data type names returned by DMV (integer codes → human labels)
_DATATYPE_MAP = {
    "2": "int64",
    "6": "double",
    "8": "datetime",
    "10": "string",
    "11": "boolean",
    "17": "int64",
    "19": "decimal",
    "72": "string",
    "": "unknown",
}

_EMBEDDING_DIM = 384  # all-MiniLM-L6-v2


def _friendly_dtype(raw: str) -> str:
    return _DATATYPE_MAP.get(str(raw).strip(), str(raw))


def _dataset_key(workspace_id: str, dataset_id: str) -> str:
    def s(v: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]", "_", v)[:40]
    return f"{s(workspace_id)}__{s(dataset_id)}" if workspace_id else s(dataset_id)


class SchemaVectorStore:
    """
    PostgreSQL + pgvector store for Power BI semantic model metadata.

    One dataset_key per (workspace_id, dataset_id) — rows isolated by key.
    Survives restarts without re-embedding when the semantic model is unchanged.
    """

    def __init__(
        self,
        workspace_id: str,
        dataset_id: str,
        db_url: Optional[str] = None,
        embedding_model: str = "all-MiniLM-L6-v2",
        refresh_check_interval_s: int = 300,
    ):
        self.workspace_id = workspace_id
        self.dataset_id = dataset_id
        self.dataset_key = _dataset_key(workspace_id, dataset_id)
        self.refresh_check_interval_s = refresh_check_interval_s

        self._db_url = db_url or os.getenv("DATABASE_URL")
        if not self._db_url:
            raise EnvironmentError("DATABASE_URL env var is required for pgvector store.")

        print(f"[RAG] Loading embedding model: {embedding_model}")
        self.model = SentenceTransformer(embedding_model)

        self._conn = self._connect()
        self._init_tables()

        self._last_check_ts: float = 0.0
        self._last_dataset_refresh: Optional[str] = self._load_last_refresh()

    # ------------------------------------------------------------------
    # DB helpers
    # ------------------------------------------------------------------

    def _connect(self):
        conn = psycopg2.connect(self._db_url)
        conn.autocommit = False
        register_vector(conn)
        return conn

    def _cur(self):
        """Return a cursor; rollback any failed transaction then reconnect if dropped."""
        try:
            # If the connection is in a failed-transaction state all queries
            # silently return nothing.  Rollback to clear it.
            if self._conn.status == psycopg2.extensions.STATUS_IN_TRANSACTION:
                try:
                    self._conn.rollback()
                except Exception:
                    self._conn = self._connect()
            # Lightweight ping — raises if TCP connection is gone
            self._conn.isolation_level  # noqa: B018
        except Exception:
            self._conn = self._connect()
        return self._conn.cursor()

    def _init_tables(self) -> None:
        with self._cur() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS schema_chunks (
                    id          SERIAL PRIMARY KEY,
                    dataset_key TEXT        NOT NULL,
                    chunk_id    TEXT        NOT NULL,
                    chunk_type  TEXT        NOT NULL,
                    document    TEXT        NOT NULL,
                    embedding   vector({_EMBEDDING_DIM}),
                    metadata    JSONB,
                    created_at  TIMESTAMPTZ DEFAULT NOW(),
                    UNIQUE (dataset_key, chunk_id)
                );
            """)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS schema_chunks_embedding_idx
                ON schema_chunks USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 50);
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS schema_meta (
                    dataset_key  TEXT PRIMARY KEY,
                    last_refresh TEXT,
                    updated_at   TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            self._conn.commit()
        print(f"[RAG] Postgres tables ready (dataset_key={self.dataset_key})")

    def _load_last_refresh(self) -> Optional[str]:
        with self._cur() as cur:
            cur.execute(
                "SELECT last_refresh FROM schema_meta WHERE dataset_key = %s",
                (self.dataset_key,),
            )
            row = cur.fetchone()
            return row[0] if row else None

    def _save_last_refresh(self, ts: Optional[str]) -> None:
        with self._cur() as cur:
            cur.execute("""
                INSERT INTO schema_meta (dataset_key, last_refresh, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (dataset_key)
                DO UPDATE SET last_refresh = EXCLUDED.last_refresh,
                              updated_at   = NOW();
            """, (self.dataset_key, ts))
            self._conn.commit()

    def _count(self) -> int:
        with self._cur() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM schema_chunks WHERE dataset_key = %s",
                (self.dataset_key,),
            )
            return cur.fetchone()[0]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        try:
            return self._count() > 0
        except Exception:
            try:
                self._conn.rollback()
            except Exception:
                self._conn = self._connect()
            return False

    # ------------------------------------------------------------------
    # One-time (or periodic) schema indexing from PowerBI connector
    # ------------------------------------------------------------------

    def index_from_connector(self, connector, force: bool = False) -> None:
        refresh_info = connector.get_dataset_refresh_info()
        current_refresh = refresh_info.get("last_refresh")

        if not force and self.is_ready and current_refresh == self._last_dataset_refresh:
            print(
                f"[RAG] Schema up-to-date ({self._count()} chunks, "
                f"last_refresh={current_refresh}). Skipping re-index."
            )
            return

        if self.is_ready and current_refresh != self._last_dataset_refresh:
            print(f"[RAG] Dataset refresh detected ({self._last_dataset_refresh} → {current_refresh}). Re-indexing.")

        print("[RAG] Fetching full semantic model schema via DMV queries...")
        schema = connector.get_full_schema()

        # Wipe existing chunks for this dataset
        with self._cur() as cur:
            cur.execute(
                "DELETE FROM schema_chunks WHERE dataset_key = %s",
                (self.dataset_key,),
            )
            self._conn.commit()

        self._index_schema(schema)

        self._last_dataset_refresh = current_refresh
        self._last_check_ts = time.time()
        self._save_last_refresh(current_refresh)

        print(
            f"[RAG] Schema indexed: {self._count()} chunks "
            f"({len(schema['tables'])} tables, {len(schema['relationships'])} relationships)"
        )

    def _index_schema(self, schema: Dict[str, Any]) -> None:
        docs, metas, chunk_ids = [], [], []

        for table in schema.get("tables", []):
            tname = table["name"]
            columns = [c for c in table.get("columns", []) if not c.get("is_hidden")]
            measures = table.get("measures", [])

            visible_cols = ", ".join(c["name"] for c in columns[:30])
            table_doc = (
                f"Table: {tname}\n"
                f"Visible Columns: {visible_cols or 'none'}\n"
                f"Measures: {', '.join(m['name'] for m in measures) or 'none'}"
            )
            if table.get("is_hidden"):
                table_doc += "\n[Hidden table]"
            docs.append(table_doc)
            metas.append({"type": "table_summary", "table": tname})
            chunk_ids.append(f"table__{tname}")

            for col in columns:
                dtype = _friendly_dtype(str(col.get("data_type", "")))
                col_doc = f"Table: {tname} | Column: {col['name']} | Type: {dtype}"
                if col.get("description"):
                    col_doc += f" | {col['description']}"
                docs.append(col_doc)
                metas.append({"type": "column", "table": tname, "column": col["name"], "col_type": dtype})
                chunk_ids.append(f"col__{tname}__{col['name']}")

            for m in measures:
                measure_doc = (
                    f"Measure: [{m['name']}] (in table {tname})\n"
                    f"DAX: {m['expression'][:300]}"
                )
                if m.get("description"):
                    measure_doc += f"\nDescription: {m['description']}"
                docs.append(measure_doc)
                metas.append({"type": "measure", "table": tname, "measure": m["name"], "expression": m["expression"][:300]})
                chunk_ids.append(f"measure__{tname}__{m['name']}")

        for i, rel in enumerate(schema.get("relationships", [])):
            status = "active" if rel.get("is_active") else "inactive"
            rel_doc = (
                f"Relationship ({status}): "
                f"{rel['from_table']}[{rel['from_column']}] "
                f"→ {rel['to_table']}[{rel['to_column']}]"
            )
            docs.append(rel_doc)
            metas.append({"type": "relationship", "from_table": rel["from_table"], "to_table": rel["to_table"]})
            chunk_ids.append(f"rel__{i}__{rel['from_table']}__{rel['to_table']}")

        self._upsert_chunks(docs, metas, chunk_ids)

    def index_domain_context(self, domain_info: str) -> None:
        if domain_info.strip():
            self._upsert_chunks(
                [f"Domain Context:\n{domain_info}"],
                [{"type": "domain"}],
                ["domain__context"],
            )

    def _upsert_chunks(self, docs: List[str], metas: List[Dict], chunk_ids: List[str]) -> None:
        if not docs:
            return
        print(f"[RAG] Embedding {len(docs)} chunks...")
        embeddings = self.model.encode(docs, normalize_embeddings=True, show_progress_bar=False)
        with self._cur() as cur:
            psycopg2.extras.execute_batch(
                cur,
                """
                INSERT INTO schema_chunks
                    (dataset_key, chunk_id, chunk_type, document, embedding, metadata)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (dataset_key, chunk_id)
                DO UPDATE SET document  = EXCLUDED.document,
                              embedding = EXCLUDED.embedding,
                              metadata  = EXCLUDED.metadata,
                              created_at = NOW();
                """,
                [
                    (
                        self.dataset_key,
                        chunk_ids[i],
                        metas[i].get("type", "unknown"),
                        docs[i],
                        embeddings[i].tolist(),
                        json.dumps(metas[i]),
                    )
                    for i in range(len(docs))
                ],
                page_size=200,
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Periodic refresh check
    # ------------------------------------------------------------------

    def check_and_refresh(self, connector) -> bool:
        now = time.time()
        if now - self._last_check_ts < self.refresh_check_interval_s:
            return False
        self._last_check_ts = now
        refresh_info = connector.get_dataset_refresh_info()
        current_refresh = refresh_info.get("last_refresh")
        if current_refresh and current_refresh != self._last_dataset_refresh:
            print(f"[RAG] Periodic check: dataset refreshed at {current_refresh}. Re-indexing...")
            self.index_from_connector(connector, force=True)
            return True
        return False

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 8,
        type_filter: Optional[str] = None,
        min_score: float = 0.15,
    ) -> List[Dict]:
        if not self.is_ready:
            return []
        q_emb = self.model.encode([query], normalize_embeddings=True)[0].tolist()
        where = "AND chunk_type = %s" if type_filter else ""
        params = [self.dataset_key, q_emb]
        if type_filter:
            params.append(type_filter)
        params.append(k)
        with self._cur() as cur:
            cur.execute(f"""
                SELECT document, metadata,
                       1 - (embedding <=> %s::vector) AS score
                FROM schema_chunks
                WHERE dataset_key = %s {where}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """, [q_emb, self.dataset_key] + ([type_filter] if type_filter else []) + [q_emb, k])
            rows = cur.fetchall()
        return [
            {"text": row[0], "metadata": row[1], "score": float(row[2])}
            for row in rows
            if float(row[2]) >= min_score
        ]

    def get_relevant_schema_context(self, query: str, k: int = 12) -> str:
        results = self.search(query, k=k)
        if not results:
            return "No schema context available — schema may not be indexed yet."
        lines = ["### Relevant Semantic Model Context (retrieved by semantic similarity):"]
        for r in results:
            t = r["metadata"].get("type", "")
            if t in ("table_summary", "measure", "domain"):
                lines.append(f"\n{r['text']}")
            elif t == "column":
                lines.append(f"  {r['text']}")
            elif t == "relationship":
                lines.append(f"\n  {r['text']}")
        return "\n".join(lines)

    def get_relevant_tables(self, query: str, k: int = 5) -> List[str]:
        results = self.search(query, k=k * 3, type_filter="table_summary")
        seen: set = set()
        tables: List[str] = []
        for r in results:
            t = r["metadata"].get("table", "")
            if t and t not in seen:
                tables.append(t)
                seen.add(t)
            if len(tables) >= k:
                break
        return tables

    def get_measures_context(self, query: str, k: int = 5) -> str:
        results = self.search(query, k=k, type_filter="measure")
        if not results:
            return ""
        lines = ["### Existing Measures (consider reusing in DAX):"]
        for r in results:
            lines.append(f"  {r['text']}")
        return "\n".join(lines)

    def get_relationships_context(self) -> str:
        with self._cur() as cur:
            cur.execute(
                "SELECT document FROM schema_chunks WHERE dataset_key = %s AND chunk_type = 'relationship'",
                (self.dataset_key,),
            )
            rows = cur.fetchall()
        if not rows:
            return ""
        lines = ["### Table Relationships (for RELATED / USERELATIONSHIP):"]
        lines.extend(f"  {row[0]}" for row in rows)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        with self._cur() as cur:
            cur.execute(
                "SELECT chunk_type, COUNT(*) FROM schema_chunks WHERE dataset_key = %s GROUP BY chunk_type",
                (self.dataset_key,),
            )
            counts = {row[0]: row[1] for row in cur.fetchall()}
        return {
            "dataset_key": self.dataset_key,
            "total_chunks": sum(counts.values()),
            "by_type": counts,
            "is_ready": self.is_ready,
            "last_dataset_refresh": self._last_dataset_refresh,
        }

