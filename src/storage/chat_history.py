"""
Chat History — PostgreSQL + pgvector backed store with semantic search.

Table: chat_messages
  id         UUID PRIMARY KEY
  session_id TEXT
  role       TEXT  (user | assistant)
  content    TEXT
  embedding  vector(384)
  metadata   JSONB
  created_at TIMESTAMPTZ

Same DATABASE_URL as the schema store — one Postgres DB for everything.
"""

import json
import os
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

_EMBEDDING_DIM = 384


class ChatHistoryManager:
    """
    PostgreSQL + pgvector chat history with per-session isolation and semantic search.
    """

    def __init__(
        self,
        db_url: Optional[str] = None,
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self._db_url = db_url or os.getenv("DATABASE_URL")
        if not self._db_url:
            raise EnvironmentError("DATABASE_URL env var is required for chat history.")

        print(f"[Chat] Loading embedding model: {embedding_model}")
        self.model = SentenceTransformer(embedding_model)

        self._conn = self._connect()
        self._init_tables()

    # ------------------------------------------------------------------
    # DB helpers
    # ------------------------------------------------------------------

    def _connect(self):
        conn = psycopg2.connect(self._db_url)
        conn.autocommit = False
        register_vector(conn)
        return conn

    def _cur(self):
        try:
            self._conn.isolation_level
        except Exception:
            self._conn = self._connect()
        return self._conn.cursor()

    def _init_tables(self) -> None:
        with self._cur() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
                    session_id TEXT        NOT NULL,
                    role       TEXT        NOT NULL,
                    content    TEXT        NOT NULL,
                    embedding  vector({_EMBEDDING_DIM}),
                    metadata   JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS chat_messages_session_idx
                ON chat_messages (session_id);
            """)
            self._conn.commit()
        print("[Chat] Postgres chat_messages table ready")

    # ------------------------------------------------------------------
    # Add message
    # ------------------------------------------------------------------

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        embedding = self.model.encode(content, normalize_embeddings=True).tolist()
        with self._cur() as cur:
            cur.execute("""
                INSERT INTO chat_messages
                    (session_id, role, content, embedding, metadata)
                VALUES (%s, %s, %s, %s, %s);
            """, (session_id, role, content, embedding, json.dumps(metadata or {})))
            self._conn.commit()

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def get_session_messages(
        self, session_id: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        with self._cur() as cur:
            cur.execute("""
                SELECT session_id, role, content, metadata, created_at
                FROM chat_messages
                WHERE session_id = %s
                ORDER BY created_at ASC
                LIMIT %s;
            """, (session_id, limit))
            rows = cur.fetchall()
        return [
            {
                "session_id": row[0],
                "role": row[1],
                "content": row[2],
                "metadata": row[3],
                "created_at": str(row[4]),
            }
            for row in rows
        ]

    def search_similar_messages(
        self,
        query: str,
        limit: int = 5,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        q_emb = self.model.encode(query, normalize_embeddings=True).tolist()
        where = "WHERE session_id = %s" if session_id else ""
        params = [q_emb] + ([session_id] if session_id else []) + [q_emb, limit]
        with self._cur() as cur:
            cur.execute(f"""
                SELECT session_id, role, content, metadata,
                       1 - (embedding <=> %s::vector) AS score
                FROM chat_messages
                {where}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """, params)
            rows = cur.fetchall()
        return [
            {
                "session_id": row[0],
                "role": row[1],
                "content": row[2],
                "metadata": row[3],
                "similarity_score": float(row[4]),
            }
            for row in rows
            if float(row[4]) > 0.1
        ]

    def get_recent_context(self, session_id: str, n: int = 6) -> str:
        msgs = self.get_session_messages(session_id, limit=n)
        if not msgs:
            return ""
        lines = []
        for m in msgs:
            prefix = "User" if m["role"] == "user" else "Assistant"
            lines.append(f"{prefix}: {m['content'][:300]}")
        return "\n".join(lines)

    def create_session(self) -> str:
        return str(uuid.uuid4())

    def clear_session(self, session_id: str) -> None:
        with self._cur() as cur:
            cur.execute("DELETE FROM chat_messages WHERE session_id = %s;", (session_id,))
            self._conn.commit()

    def __len__(self) -> int:
        with self._cur() as cur:
            cur.execute("SELECT COUNT(*) FROM chat_messages;")
            return cur.fetchone()[0]

