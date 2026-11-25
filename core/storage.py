import os
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from core.config import DEFAULT_DB_PATH

PROTECTED_CLUSTER_STATUSES = {
    "GOLDEN_CASE",
    "MVP_TESTING",
    "REVENUE_VERIFIED",
    "MARKET_FAILED",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RadarStorage:
    """基于 SQLite WAL + 内存 Float32 向量点积的轻量化状态与记忆引擎"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = str(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()
        self._migrate_schema()

    def close(self):
        if self.conn:
            self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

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
            item_type TEXT NOT NULL, -- 'SIGNAL' | 'CLUSTER' | 'REFLECTION_NEG' | 'REFLECTION_POS' | 'BENCHMARK_ALPHA' | 'REVENUE_WIN' | 'MARKET_FAILURE' | 'NOISE'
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
            representative_title TEXT,
            sample_json TEXT,
            status TEXT DEFAULT 'PENDING_EVAL', -- 'PENDING_EVAL' | 'EVALUATED' | 'IGNORED_NOISE' | 'GOLDEN_CASE' | 'MVP_TESTING' | 'REVENUE_VERIFIED' | 'MARKET_FAILED'
            expected_verdict TEXT DEFAULT NULL, -- 'APPROVE' | 'REJECT' (for GOLDEN_CASE regression)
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
            mem_type TEXT NOT NULL, -- 'REFLECTION_NEG' | 'REFLECTION_POS' | 'BENCHMARK_ALPHA' | 'REVENUE_WIN' | 'MARKET_FAILURE'
            track TEXT DEFAULT 'both', -- 'commercial' | 'technical' | 'both'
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
            outcome TEXT DEFAULT 'TESTING', -- 'TESTING' | 'REVENUE_VERIFIED' | 'MARKET_FAILED'
            notes TEXT DEFAULT '',
            reflected INTEGER DEFAULT 0,
            updated_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_signals_eco_type ON raw_signals(ecosystem, signal_type);
        CREATE INDEX IF NOT EXISTS idx_embeddings_type ON embeddings(item_type);
        CREATE INDEX IF NOT EXISTS idx_clusters_eco_status ON clusters(ecosystem, status);
        CREATE INDEX IF NOT EXISTS idx_evals_cluster ON evaluations(cluster_id, eval_id DESC);
        CREATE INDEX IF NOT EXISTS idx_telemetry_cluster ON mvp_telemetry(cluster_id);
        """)
        self.conn.commit()

    def _migrate_schema(self):
        """幂等补齐旧版本数据库缺少的字段，确保平滑升级"""
        migrations = [
            ("clusters", "expected_verdict", "TEXT DEFAULT NULL"),
            ("clusters", "unique_authors", "INTEGER DEFAULT 1"),
            ("calibration_memory", "track", "TEXT DEFAULT 'both'"),
            ("mvp_telemetry", "outcome", "TEXT DEFAULT 'TESTING'"),
            ("mvp_telemetry", "reflected", "INTEGER DEFAULT 0"),
        ]
        for table, col, col_def in migrations:
            existing = {
                r["name"]
                for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if col not in existing:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")
        self.conn.commit()

    def upsert_signal(self, sig: Dict[str, Any]) -> bool:
        """去重写入原始信号，若为新信号返回 True；旧信号更新互动指标"""
        cur = self.conn.cursor()
        cur.execute("SELECT 1 FROM raw_signals WHERE signal_id = ?", (sig["signal_id"],))
        exists = cur.fetchone() is not None
        if exists:
            cur.execute("""
                UPDATE raw_signals
                SET views = MAX(views, ?),
                    replies = MAX(replies, ?),
                    likes = MAX(likes, ?),
                    author_hint = CASE WHEN LENGTH(?) > LENGTH(author_hint) THEN ? ELSE author_hint END,
                    content = CASE WHEN LENGTH(?) > LENGTH(content) THEN ? ELSE content END
                WHERE signal_id = ?
            """, (
                sig.get("views", 0),
                sig.get("replies", 0),
                sig.get("likes", 0),
                sig.get("author_hint", ""),
                sig.get("author_hint", ""),
                sig.get("content", ""),
                sig.get("content", ""),
                sig["signal_id"],
            ))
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

    def bind_signals_to_cluster(self, signal_ids: List[str], cluster_id: str):
        if not signal_ids:
            return
        placeholders = ",".join("?" for _ in signal_ids)
        self.conn.execute(
            f"UPDATE raw_signals SET cluster_id = ?, status = 'CLUSTERED' WHERE signal_id IN ({placeholders})",
            [cluster_id, *signal_ids],
        )
        self.conn.commit()

    def get_enriched_signal_ids(self, ecosystem: str, min_content_len: int = 350) -> set[str]:
        """返回已完成深度正文/高赞回复抓取的 signal_id 集合，避免重复采集浪费外部请求配额"""
        rows = self.conn.execute(
            "SELECT signal_id FROM raw_signals WHERE ecosystem = ? AND (content LIKE '%[高赞回复]%' OR LENGTH(content) >= ?)",
            (ecosystem, min_content_len),
        ).fetchall()
        return {r["signal_id"] for r in rows}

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
        return np.frombuffer(row["vec_blob"], dtype=np.float32).copy()

    def search_similar(
        self,
        query_vec: np.ndarray,
        item_type: str,
        top_k: int = 3,
        min_sim: float = 0.65,
        allowed_ids: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """内存矩阵余弦相似度检索"""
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

    def find_matching_cluster_id(
        self,
        ecosystem: str,
        centroid: np.ndarray,
        min_sim: float = 0.85,
        exclude_ids: Optional[set[str]] = None,
    ) -> Optional[str]:
        """跨轮次聚类稳定性保护：通过质心相似度复用已有 cluster_id，避免历史评估与遥测孤儿化"""
        rows = self.conn.execute(
            "SELECT cluster_id FROM clusters WHERE ecosystem = ?",
            (ecosystem,),
        ).fetchall()
        cand_ids = [
            r["cluster_id"]
            for r in rows
            if not exclude_ids or r["cluster_id"] not in exclude_ids
        ]
        if not cand_ids:
            return None
        hits = self.search_similar(centroid, item_type="CLUSTER", top_k=1, min_sim=min_sim, allowed_ids=cand_ids)
        return hits[0][0] if hits else None

    def save_cluster(self, c: Dict[str, Any]):
        """增量保存聚类结果，保护 GOLDEN_CASE / MVP_TESTING / REVENUE_VERIFIED / MARKET_FAILED 不被覆写"""
        existing = self.conn.execute(
            "SELECT status, expected_verdict FROM clusters WHERE cluster_id = ?",
            (c["cluster_id"],),
        ).fetchone()

        status = c.get("status", "PENDING_EVAL")
        expected_verdict = c.get("expected_verdict")

        if existing:
            prev_status = existing["status"]
            if prev_status in PROTECTED_CLUSTER_STATUSES and status != "IGNORED_NOISE":
                status = prev_status
            if expected_verdict is None:
                expected_verdict = existing["expected_verdict"]

        self.conn.execute("""
            INSERT OR REPLACE INTO clusters (
                cluster_id, ecosystem, topic_count, unique_authors, total_views, total_replies,
                heat_score, velocity_score, representative_title, sample_json,
                status, expected_verdict, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            c["cluster_id"], c["ecosystem"], c["topic_count"], c.get("unique_authors", c["topic_count"]),
            c["total_views"], c["total_replies"],
            c["heat_score"], c.get("velocity_score", 1.0), c["representative_title"],
            json.dumps(c["sample_topics"], ensure_ascii=False),
            status, expected_verdict, utc_now()
        ))
        self.conn.commit()
        c["status"] = status
        c["expected_verdict"] = expected_verdict

    def get_cluster(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM clusters WHERE cluster_id = ?", (cluster_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["sample_topics"] = json.loads(d["sample_json"]) if d.get("sample_json") else []
        return d

    def list_clusters_for_eval(self, ecosystem: str, top_n: int = 8, golden_only: bool = False) -> List[Dict[str, Any]]:
        if golden_only:
            rows = self.conn.execute(
                "SELECT * FROM clusters WHERE ecosystem = ? AND status IN ('GOLDEN_CASE', 'REVENUE_VERIFIED', 'MARKET_FAILED') ORDER BY heat_score DESC",
                (ecosystem,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM clusters WHERE ecosystem = ? AND status != 'IGNORED_NOISE' ORDER BY heat_score DESC LIMIT ?",
                (ecosystem, top_n),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sample_topics"] = json.loads(d["sample_json"]) if d.get("sample_json") else []
            out.append(d)
        return out

    def update_cluster_status(self, cluster_id: str, status: str, expected_verdict: Optional[str] = None):
        if expected_verdict is not None:
            self.conn.execute(
                "UPDATE clusters SET status = ?, expected_verdict = ?, updated_at = ? WHERE cluster_id = ?",
                (status, expected_verdict, utc_now(), cluster_id),
            )
        else:
            self.conn.execute(
                "UPDATE clusters SET status = ?, updated_at = ? WHERE cluster_id = ?",
                (status, utc_now(), cluster_id),
            )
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
        # 仅在非受保护状态时推进为 EVALUATED，绝不破坏 GOLDEN_CASE / REVENUE_VERIFIED 等标记
        self.conn.execute(
            """
            UPDATE clusters SET status = 'EVALUATED', updated_at = ?
            WHERE cluster_id = ? AND status NOT IN ('GOLDEN_CASE', 'MVP_TESTING', 'REVENUE_VERIFIED', 'MARKET_FAILED')
            """,
            (utc_now(), ev["cluster_id"]),
        )
        self.conn.commit()

    def get_latest_evaluation(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM evaluations WHERE cluster_id = ? ORDER BY eval_id DESC LIMIT 1",
            (cluster_id,),
        ).fetchone()
        return dict(row) if row else None

    def add_calibration_memory(
        self,
        mem_id: str,
        mem_type: str,
        ecosystem: str,
        summary: str,
        lesson: str,
        vec: Optional[np.ndarray] = None,
        weight: float = 1.0,
        track: str = "both",
    ):
        self.conn.execute("""
            INSERT OR REPLACE INTO calibration_memory (
                mem_id, mem_type, track, ecosystem, summary, lesson, confidence_weight, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (mem_id, mem_type, track, ecosystem, summary, lesson, weight, utc_now()))
        if vec is not None:
            self.save_embedding(mem_id, mem_type, vec)
        self.conn.commit()

    def get_calibration_memories(self, mem_ids: List[str], track: Optional[str] = None) -> List[Dict[str, Any]]:
        if not mem_ids:
            return []
        placeholders = ",".join("?" for _ in mem_ids)
        if track:
            rows = self.conn.execute(
                f"SELECT * FROM calibration_memory WHERE mem_id IN ({placeholders}) AND (track = ? OR track = 'both')",
                [*mem_ids, track],
            ).fetchall()
        else:
            rows = self.conn.execute(
                f"SELECT * FROM calibration_memory WHERE mem_id IN ({placeholders})",
                mem_ids,
            ).fetchall()
        # 按 confidence_weight 降序排列，高置信市场真金白银经验优先
        result = [dict(r) for r in rows]
        result.sort(key=lambda x: float(x.get("confidence_weight", 1.0)), reverse=True)
        return result

    def record_telemetry(
        self,
        cluster_id: str,
        mvp_name: str,
        target_url: str = "",
        clicks: int = 0,
        leads: int = 0,
        paid_conversions: int = 0,
        revenue_usd: float = 0.0,
        notes: str = "",
        conclude_failed: bool = False,
    ) -> Dict[str, Any]:
        """记录 L5 真实市场遥测，严格区分 TESTING / REVENUE_VERIFIED / MARKET_FAILED"""
        if paid_conversions > 0 or revenue_usd > 0.0:
            outcome = "REVENUE_VERIFIED"
            cluster_status = "REVENUE_VERIFIED"
            expected_verdict = "APPROVE"
        elif conclude_failed:
            outcome = "MARKET_FAILED"
            cluster_status = "MARKET_FAILED"
            expected_verdict = "REJECT"
        else:
            outcome = "TESTING"
            cluster_status = "MVP_TESTING"
            expected_verdict = None

        cur = self.conn.cursor()
        cur.execute("""
            INSERT INTO mvp_telemetry (
                cluster_id, mvp_name, target_url, clicks, leads, paid_conversions,
                revenue_usd, outcome, notes, reflected, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
        """, (
            cluster_id, mvp_name, target_url, clicks, leads, paid_conversions,
            revenue_usd, outcome, notes, utc_now()
        ))
        telemetry_id = cur.lastrowid
        self.update_cluster_status(cluster_id, cluster_status, expected_verdict=expected_verdict)
        return {
            "telemetry_id": telemetry_id,
            "cluster_id": cluster_id,
            "mvp_name": mvp_name,
            "clicks": clicks,
            "leads": leads,
            "paid_conversions": paid_conversions,
            "revenue_usd": revenue_usd,
            "outcome": outcome,
            "notes": notes,
        }

    def mark_telemetry_reflected(self, telemetry_id: int):
        self.conn.execute("UPDATE mvp_telemetry SET reflected = 1 WHERE telemetry_id = ?", (telemetry_id,))
        self.conn.commit()

    def get_dashboard_stats(self) -> Dict[str, Any]:
        signals_by_eco = [
            dict(r) for r in self.conn.execute(
                "SELECT ecosystem, signal_type, COUNT(*) as cnt FROM raw_signals GROUP BY ecosystem, signal_type"
            ).fetchall()
        ]
        clusters_by_status = [
            dict(r) for r in self.conn.execute(
                "SELECT ecosystem, status, COUNT(*) as cnt FROM clusters GROUP BY ecosystem, status"
            ).fetchall()
        ]
        top_candidates = [
            dict(r) for r in self.conn.execute("""
                SELECT e.cluster_id, e.ecosystem, e.final_score, e.verdict_status,
                       e.commercial_plugin, e.technical_plugin, c.representative_title, c.status
                FROM evaluations e
                JOIN (
                    SELECT cluster_id, MAX(eval_id) AS max_id FROM evaluations GROUP BY cluster_id
                ) latest ON e.eval_id = latest.max_id
                JOIN clusters c ON e.cluster_id = c.cluster_id
                WHERE e.verdict_status = 'CANDIDATE_MVP'
                ORDER BY e.final_score DESC
                LIMIT 10
            """).fetchall()
        ]
        telemetry_summary = dict(self.conn.execute("""
            SELECT COUNT(*) as total_records,
                   COALESCE(SUM(clicks), 0) as total_clicks,
                   COALESCE(SUM(leads), 0) as total_leads,
                   COALESCE(SUM(paid_conversions), 0) as total_paid,
                   COALESCE(SUM(revenue_usd), 0.0) as total_revenue_usd,
                   COALESCE(SUM(CASE WHEN outcome = 'REVENUE_VERIFIED' THEN 1 ELSE 0 END), 0) as wins,
                   COALESCE(SUM(CASE WHEN outcome = 'MARKET_FAILED' THEN 1 ELSE 0 END), 0) as failures
            FROM mvp_telemetry
        """).fetchone())
        memory_counts = [
            dict(r) for r in self.conn.execute(
                "SELECT mem_type, track, COUNT(*) as cnt FROM calibration_memory GROUP BY mem_type, track"
            ).fetchall()
        ]
        return {
            "signals": signals_by_eco,
            "clusters": clusters_by_status,
            "top_candidates": top_candidates,
            "telemetry": telemetry_summary,
            "memories": memory_counts,
        }
