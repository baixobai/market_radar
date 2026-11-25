import os
import json
import sqlite3
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
import numpy as np


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RadarStorage:
    """基于 SQLite WAL + 内存 Float32 向量点积的轻量化状态与记忆引擎"""

    def __init__(self, db_path: str = "/work/test_progs/market_radar/data/radar.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self):
        cur = self.conn.cursor()
        cur.executescript("""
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
            signal_type TEXT DEFAULT 'PAIN',
            cluster_id TEXT DEFAULT NULL,
            status TEXT DEFAULT 'NEW',
            created_at TEXT,
            ingested_at TEXT
        );

        CREATE TABLE IF NOT EXISTS embeddings (
            item_id TEXT PRIMARY KEY,
            item_type TEXT NOT NULL, -- 'SIGNAL' | 'CLUSTER' | 'REFLECTION' | 'BENCHMARK' | 'NOISE'
            vec_blob BLOB NOT NULL,
            dim INTEGER NOT NULL,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS clusters (
            cluster_id TEXT PRIMARY KEY,
            ecosystem TEXT NOT NULL,
            topic_count INTEGER DEFAULT 1,
            total_views INTEGER DEFAULT 0,
            total_replies INTEGER DEFAULT 0,
            heat_score REAL DEFAULT 0.0,
            velocity_score REAL DEFAULT 1.0,
            representative_title TEXT,
            sample_json TEXT,
            status TEXT DEFAULT 'PENDING_EVAL', -- 'PENDING_EVAL' | 'EVALUATED' | 'IGNORED_NOISE' | 'GOLDEN_CASE'
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS evaluations (
            eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
            cluster_id TEXT NOT NULL,
            ecosystem TEXT NOT NULL,
            commercial_plugin TEXT NOT NULL,
            technical_plugin TEXT NOT NULL,
            final_score REAL NOT NULL,
            verdict_status TEXT NOT NULL, -- 'CANDIDATE_MVP' | 'DISCARD_VENDOR_BUG' | 'DISCARD_LOW_WTP' | 'DISCARD_LOW_MOAT'
            commercial_json TEXT NOT NULL,
            technical_json TEXT NOT NULL,
            evaluated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS calibration_memory (
            mem_id TEXT PRIMARY KEY,
            mem_type TEXT NOT NULL, -- 'REFLECTION_NEG' | 'REFLECTION_POS' | 'BENCHMARK_ALPHA'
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
            notes TEXT DEFAULT '',
            updated_at TEXT
        );
        """)
        self.conn.commit()

    def upsert_signal(self, sig: Dict[str, Any]) -> bool:
        """去重写入原始信号，若为新信号返回 True"""
        cur = self.conn.cursor()
        cur.execute("SELECT 1 FROM raw_signals WHERE signal_id = ?", (sig["signal_id"],))
        exists = cur.fetchone() is not None
        if exists:
            cur.execute("""
                UPDATE raw_signals SET views = MAX(views, ?), replies = MAX(replies, ?), likes = MAX(likes, ?)
                WHERE signal_id = ?
            """, (sig.get("views", 0), sig.get("replies", 0), sig.get("likes", 0), sig["signal_id"]))
            self.conn.commit()
            return False

        cur.execute("""
            INSERT INTO raw_signals (
                signal_id, source, ecosystem, author_hint, title, content, url,
                views, replies, likes, signal_type, status, created_at, ingested_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'NEW', ?, ?)
        """, (
            sig["signal_id"], sig["source"], sig["ecosystem"], sig.get("author_hint", ""),
            sig["title"], sig["content"], sig.get("url", ""),
            sig.get("views", 0), sig.get("replies", 0), sig.get("likes", 0),
            sig.get("signal_type", "PAIN"), sig.get("created_at", ""), utc_now()
        ))
        self.conn.commit()
        return True

    def save_embedding(self, item_id: str, item_type: str, vec: np.ndarray):
        vec32 = np.asarray(vec, dtype=np.float32)
        norm = np.linalg.norm(vec32)
        if norm > 0:
            vec32 = vec32 / norm
        self.conn.execute("""
            INSERT OR REPLACE INTO embeddings (item_id, item_type, vec_blob, dim, updated_at)
            VALUES (?, ?, ?, ?, ?)
        """, (item_id, item_type, vec32.tobytes(), len(vec32), utc_now()))
        self.conn.commit()

    def get_embedding(self, item_id: str) -> Optional[np.ndarray]:
        row = self.conn.execute("SELECT vec_blob, dim FROM embeddings WHERE item_id = ?", (item_id,)).fetchone()
        if not row:
            return None
        return np.frombuffer(row["vec_blob"], dtype=np.float32)

    def search_similar(self, query_vec: np.ndarray, item_type: str, top_k: int = 3, min_sim: float = 0.65) -> List[Tuple[str, float]]:
        """内存矩阵余弦相似度检索"""
        rows = self.conn.execute("SELECT item_id, vec_blob FROM embeddings WHERE item_type = ?", (item_type,)).fetchall()
        if not rows:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        qn = np.linalg.norm(q)
        if qn > 0:
            q = q / qn

        ids = [r["item_id"] for r in rows]
        mat = np.vstack([np.frombuffer(r["vec_blob"], dtype=np.float32) for r in rows])
        sims = mat @ q
        ranked_idx = np.argsort(-sims)
        results = []
        for idx in ranked_idx[:top_k]:
            score = float(sims[idx])
            if score >= min_sim:
                results.append((ids[idx], score))
        return results

    def save_cluster(self, c: Dict[str, Any]):
        self.conn.execute("""
            INSERT OR REPLACE INTO clusters (
                cluster_id, ecosystem, topic_count, total_views, total_replies,
                heat_score, velocity_score, representative_title, sample_json, status, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            c["cluster_id"], c["ecosystem"], c["topic_count"], c["total_views"], c["total_replies"],
            c["heat_score"], c.get("velocity_score", 1.0), c["representative_title"],
            json.dumps(c["sample_topics"], ensure_ascii=False), c.get("status", "PENDING_EVAL"), utc_now()
        ))
        self.conn.commit()

    def save_evaluation(self, ev: Dict[str, Any]):
        self.conn.execute("""
            INSERT INTO evaluations (
                cluster_id, ecosystem, commercial_plugin, technical_plugin,
                final_score, verdict_status, commercial_json, technical_json, evaluated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ev["cluster_id"], ev["ecosystem"], ev["commercial_plugin"], ev["technical_plugin"],
            ev["final_score"], ev["verdict_status"],
            json.dumps(ev["commercial"], ensure_ascii=False),
            json.dumps(ev["technical"], ensure_ascii=False), utc_now()
        ))
        self.conn.execute("UPDATE clusters SET status = 'EVALUATED' WHERE cluster_id = ?", (ev["cluster_id"],))
        self.conn.commit()

    def add_calibration_memory(self, mem_id: str, mem_type: str, ecosystem: str, summary: str, lesson: str, vec: Optional[np.ndarray] = None, weight: float = 1.0):
        self.conn.execute("""
            INSERT OR REPLACE INTO calibration_memory (
                mem_id, mem_type, ecosystem, summary, lesson, confidence_weight, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (mem_id, mem_type, ecosystem, summary, lesson, weight, utc_now()))
        if vec is not None:
            self.save_embedding(mem_id, mem_type, vec)
        self.conn.commit()

    def get_calibration_memories(self, mem_ids: List[str]) -> List[Dict[str, Any]]:
        if not mem_ids:
            return []
        placeholders = ",".join("?" for _ in mem_ids)
        rows = self.conn.execute(f"SELECT * FROM calibration_memory WHERE mem_id IN ({placeholders})", mem_ids).fetchall()
        return [dict(r) for r in rows]
