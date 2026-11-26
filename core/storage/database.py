from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from core.common.config import DEFAULT_DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS raw_signals (
    signal_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    ecosystem TEXT NOT NULL,
    author_hint TEXT DEFAULT '',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    url TEXT DEFAULT '',
    views INTEGER DEFAULT 0,
    replies INTEGER DEFAULT 0,
    likes INTEGER DEFAULT 0,
    signal_type TEXT DEFAULT 'RAW',
    triage_confidence REAL DEFAULT NULL,
    triage_score REAL DEFAULT NULL,
    triage_json TEXT DEFAULT NULL,
    cluster_id TEXT DEFAULT NULL,
    status TEXT DEFAULT 'NEW',
    created_at TEXT,
    ingested_at TEXT
);

CREATE TABLE IF NOT EXISTS embeddings (
    item_id TEXT PRIMARY KEY,
    item_type TEXT NOT NULL,
    vec_blob BLOB NOT NULL,
    dim INTEGER NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS clusters (
    cluster_id TEXT PRIMARY KEY,
    ecosystem TEXT NOT NULL,
    topic_count INTEGER DEFAULT 1,
    unique_authors INTEGER DEFAULT 1,
    total_views INTEGER DEFAULT 0,
    total_replies INTEGER DEFAULT 0,
    heat_score REAL DEFAULT 0.0,
    velocity_score REAL DEFAULT 1.0,
    commercial_score REAL DEFAULT 0.0,
    priority_score REAL DEFAULT 0.0,
    representative_title TEXT,
    sample_json TEXT,
    status TEXT DEFAULT 'PENDING_EVAL',
    expected_verdict TEXT DEFAULT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS evaluations (
    eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id TEXT NOT NULL,
    ecosystem TEXT NOT NULL,
    commercial_plugin TEXT NOT NULL,
    technical_plugin TEXT NOT NULL,
    final_score REAL NOT NULL,
    verdict_status TEXT NOT NULL,
    commercial_json TEXT NOT NULL,
    technical_json TEXT NOT NULL,
    evaluated_at TEXT
);

CREATE TABLE IF NOT EXISTS calibration_memory (
    mem_id TEXT PRIMARY KEY,
    mem_type TEXT NOT NULL,
    track TEXT DEFAULT 'both',
    ecosystem TEXT DEFAULT 'GLOBAL',
    summary TEXT NOT NULL,
    lesson TEXT NOT NULL,
    confidence_weight REAL DEFAULT 1.0,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS mvp_telemetry (
    telemetry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id TEXT NOT NULL,
    mvp_name TEXT NOT NULL,
    target_url TEXT DEFAULT '',
    clicks INTEGER DEFAULT 0,
    leads INTEGER DEFAULT 0,
    paid_conversions INTEGER DEFAULT 0,
    revenue_usd REAL DEFAULT 0.0,
    outcome TEXT DEFAULT 'TESTING',
    notes TEXT DEFAULT '',
    reflected INTEGER DEFAULT 0,
    updated_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_signals_eco_type ON raw_signals(ecosystem, signal_type);
CREATE INDEX IF NOT EXISTS idx_embeddings_type ON embeddings(item_type);
CREATE INDEX IF NOT EXISTS idx_clusters_eco_status ON clusters(ecosystem, status);
CREATE INDEX IF NOT EXISTS idx_evals_cluster ON evaluations(cluster_id, eval_id DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_cluster ON mvp_telemetry(cluster_id);
"""

MIGRATIONS = (
    ("raw_signals", "triage_confidence", "REAL DEFAULT NULL"),
    ("raw_signals", "triage_score", "REAL DEFAULT NULL"),
    ("raw_signals", "triage_json", "TEXT DEFAULT NULL"),
    ("clusters", "expected_verdict", "TEXT DEFAULT NULL"),
    ("clusters", "unique_authors", "INTEGER DEFAULT 1"),
    ("clusters", "commercial_score", "REAL DEFAULT 0.0"),
    ("clusters", "priority_score", "REAL DEFAULT 0.0"),
    ("calibration_memory", "track", "TEXT DEFAULT 'both'"),
    ("mvp_telemetry", "outcome", "TEXT DEFAULT 'TESTING'"),
    ("mvp_telemetry", "reflected", "INTEGER DEFAULT 0"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteDatabase:
    """SQLite WAL 连接封装：负责建表、幂等字段迁移与生命周期管理。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()
        self._migrate_schema()

    def close(self) -> None:
        if self.conn:
            self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def _migrate_schema(self) -> None:
        for table_name, column_name, column_def in MIGRATIONS:
            existing = {
                row["name"]
                for row in self.conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            }
            if column_name not in existing:
                self.conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}")
        self.conn.commit()


class VectorStore:
    """基于 SQLite Float32 BLOB 与内存矩阵点积的轻量化向量检索引擎。"""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def save_embedding(self, item_id: str, item_type: str, vector: np.ndarray) -> None:
        vector32 = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vector32))
        if norm > 0:
            vector32 = vector32 / norm
        self.conn.execute(
            """
            INSERT OR REPLACE INTO embeddings (item_id, item_type, vec_blob, dim, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (item_id, item_type, vector32.tobytes(), len(vector32), utc_now()),
        )
        self.conn.commit()

    def get_embedding(self, item_id: str) -> Optional[np.ndarray]:
        row = self.conn.execute("SELECT vec_blob FROM embeddings WHERE item_id = ?", (item_id,)).fetchone()
        if not row:
            return None
        return np.frombuffer(row["vec_blob"], dtype=np.float32).copy()

    def search_similar(
        self,
        query_vector: np.ndarray,
        item_type: str,
        top_k: int = 3,
        min_similarity: float = 0.65,
        allowed_ids: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        if allowed_ids is not None:
            if not allowed_ids:
                return []
            placeholders = ",".join("?" for _ in allowed_ids)
            rows = self.conn.execute(
                f"SELECT item_id, vec_blob FROM embeddings WHERE item_type = ? AND item_id IN ({placeholders})",
                [item_type, *allowed_ids],
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT item_id, vec_blob FROM embeddings WHERE item_type = ?",
                (item_type,),
            ).fetchall()

        if not rows:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        query_norm = float(np.linalg.norm(query))
        if query_norm > 0:
            query = query / query_norm

        item_ids = [row["item_id"] for row in rows]
        matrix = np.vstack([np.frombuffer(row["vec_blob"], dtype=np.float32) for row in rows])
        similarities = matrix @ query
        ranked_indices = np.argsort(-similarities)

        results: List[Tuple[str, float]] = []
        for index in ranked_indices[:top_k]:
            similarity = float(similarities[index])
            if similarity >= min_similarity:
                results.append((item_ids[int(index)], similarity))
        return results
