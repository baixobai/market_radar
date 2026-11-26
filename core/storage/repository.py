from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from core.common.config import DEFAULT_DB_PATH
from core.common.schema import (
    ClusterStatus,
    EmbeddingType,
    PROTECTED_CLUSTER_STATUSES,
    SignalType,
    TelemetryOutcome,
    VerdictStatus,
)
from core.storage.database import SQLiteDatabase, VectorStore, utc_now


class RadarRepository:
    """Market Radar 统一领域仓储：一站式封装信号、聚类、评估、记忆与市场遥测持久化。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db = SQLiteDatabase(db_path=db_path)
        self.conn = self.db.conn
        self.vectors = VectorStore(self.conn)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> RadarRepository:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # ==================== 向量读写 ====================

    def save_embedding(self, item_id: str, item_type: str, vector: np.ndarray) -> None:
        self.vectors.save_embedding(item_id, item_type, vector)

    def get_embedding(self, item_id: str) -> Optional[np.ndarray]:
        return self.vectors.get_embedding(item_id)

    def search_similar(
        self,
        query_vector: np.ndarray,
        item_type: str,
        top_k: int = 3,
        min_similarity: float = 0.65,
        allowed_ids: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        return self.vectors.search_similar(query_vector, item_type, top_k, min_similarity, allowed_ids)

    # ==================== 信号读写 ====================

    def upsert_signal(self, signal: Dict[str, Any]) -> bool:
        exists = self.conn.execute(
            "SELECT 1 FROM raw_signals WHERE signal_id = ?",
            (signal["signal_id"],),
        ).fetchone()
        if exists:
            self.conn.execute(
                """
                UPDATE raw_signals
                SET views = MAX(views, ?),
                    replies = MAX(replies, ?),
                    likes = MAX(likes, ?),
                    author_hint = CASE WHEN LENGTH(?) > LENGTH(author_hint) THEN ? ELSE author_hint END,
                    content = CASE WHEN LENGTH(?) > LENGTH(content) THEN ? ELSE content END
                WHERE signal_id = ?
                """,
                (
                    signal.get("views", 0),
                    signal.get("replies", 0),
                    signal.get("likes", 0),
                    signal.get("author_hint", ""),
                    signal.get("author_hint", ""),
                    signal.get("content", ""),
                    signal.get("content", ""),
                    signal["signal_id"],
                ),
            )
            self.conn.commit()
            return False

        self.conn.execute(
            """
            INSERT INTO raw_signals (
                signal_id, source, ecosystem, author_hint, title, content, url,
                views, replies, likes, signal_type, status, created_at, ingested_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'NEW', ?, ?)
            """,
            (
                signal["signal_id"],
                signal["source"],
                signal["ecosystem"],
                signal.get("author_hint", ""),
                signal["title"],
                signal["content"],
                signal.get("url", ""),
                signal.get("views", 0),
                signal.get("replies", 0),
                signal.get("likes", 0),
                signal.get("signal_type", SignalType.RAW.value),
                signal.get("created_at", ""),
                utc_now(),
            ),
        )
        self.conn.commit()
        return True

    def list_signals_for_screening(self, ecosystem: str, force_rescreen: bool = False) -> List[Dict[str, Any]]:
        if force_rescreen:
            rows = self.conn.execute(
                "SELECT * FROM raw_signals WHERE ecosystem = ? AND signal_type != ?",
                (ecosystem, SignalType.BENCHMARK.value),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM raw_signals
                WHERE ecosystem = ? AND (signal_type = ? OR triage_json IS NULL) AND signal_type != ?
                """,
                (ecosystem, SignalType.RAW.value, SignalType.BENCHMARK.value),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_signal_screening(
        self,
        signal_id: str,
        signal_type: str,
        confidence: float,
        triage_score: float,
        triage_data: Dict[str, Any],
    ) -> None:
        status = (
            "TRIAGED_OUT"
            if signal_type in (SignalType.NOISE.value, SignalType.VENDOR_SIGNAL.value)
            else "TRIAGED"
        )
        self.conn.execute(
            """
            UPDATE raw_signals
            SET signal_type = ?, triage_confidence = ?, triage_score = ?, triage_json = ?, status = ?
            WHERE signal_id = ?
            """,
            (signal_type, confidence, triage_score, json.dumps(triage_data, ensure_ascii=False), status, signal_id),
        )
        self.conn.commit()

    def list_signals_by_type(
        self,
        ecosystem: str,
        signal_type: str,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        sql = """
            SELECT * FROM raw_signals
            WHERE ecosystem = ? AND signal_type = ?
            ORDER BY COALESCE(triage_score, 0) DESC, replies DESC, views DESC
        """
        params: List[Any] = [ecosystem, signal_type]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def update_signal_content(self, signal_id: str, content: str, author_hint: str = "") -> None:
        self.conn.execute(
            """
            UPDATE raw_signals
            SET content = CASE WHEN LENGTH(?) > LENGTH(content) THEN ? ELSE content END,
                author_hint = CASE WHEN LENGTH(?) > LENGTH(author_hint) THEN ? ELSE author_hint END
            WHERE signal_id = ?
            """,
            (content, content, author_hint, author_hint, signal_id),
        )
        self.conn.commit()

    def get_enriched_signal_ids(self, ecosystem: str, min_content_length: int = 350) -> Set[str]:
        rows = self.conn.execute(
            """
            SELECT signal_id FROM raw_signals
            WHERE ecosystem = ? AND (content LIKE '%[高赞回复]%' OR LENGTH(content) >= ?)
            """,
            (ecosystem, min_content_length),
        ).fetchall()
        return {row["signal_id"] for row in rows}

    def count_signals_by_type(self, ecosystem: str, signal_type: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS count FROM raw_signals WHERE ecosystem = ? AND signal_type = ?",
            (ecosystem, signal_type),
        ).fetchone()
        return int(row["count"]) if row else 0

    def bind_signals_to_cluster(self, signal_ids: List[str], cluster_id: str) -> None:
        if not signal_ids:
            return
        placeholders = ",".join("?" for _ in signal_ids)
        self.conn.execute(
            f"UPDATE raw_signals SET cluster_id = ?, status = 'CLUSTERED' WHERE signal_id IN ({placeholders})",
            [cluster_id, *signal_ids],
        )
        self.conn.commit()

    # ==================== 聚类读写 ====================

    def find_matching_cluster_id(
        self,
        ecosystem: str,
        centroid: np.ndarray,
        min_similarity: float = 0.85,
        excluded_ids: Optional[Set[str]] = None,
    ) -> Optional[str]:
        rows = self.conn.execute(
            "SELECT cluster_id FROM clusters WHERE ecosystem = ? AND status != ?",
            (ecosystem, ClusterStatus.ARCHIVED.value),
        ).fetchall()
        candidate_ids = [
            row["cluster_id"]
            for row in rows
            if not excluded_ids or row["cluster_id"] not in excluded_ids
        ]
        if not candidate_ids:
            return None
        matches = self.search_similar(
            query_vector=centroid,
            item_type=EmbeddingType.CLUSTER.value,
            top_k=1,
            min_similarity=min_similarity,
            allowed_ids=candidate_ids,
        )
        return matches[0][0] if matches else None

    def save_cluster(self, cluster: Dict[str, Any]) -> None:
        existing = self.conn.execute(
            "SELECT status, expected_verdict FROM clusters WHERE cluster_id = ?",
            (cluster["cluster_id"],),
        ).fetchone()
        status = cluster.get("status", ClusterStatus.PENDING_EVAL.value)
        expected_verdict = cluster.get("expected_verdict")

        if existing:
            prev_status = existing["status"]
            if prev_status in PROTECTED_CLUSTER_STATUSES and status != ClusterStatus.IGNORED_NOISE.value:
                status = prev_status
            if expected_verdict is None:
                expected_verdict = existing["expected_verdict"]

        self.conn.execute(
            """
            INSERT OR REPLACE INTO clusters (
                cluster_id, ecosystem, topic_count, unique_authors, total_views, total_replies,
                heat_score, velocity_score, commercial_score, priority_score,
                representative_title, sample_json, status, expected_verdict, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cluster["cluster_id"],
                cluster["ecosystem"],
                cluster["topic_count"],
                cluster.get("unique_authors", cluster["topic_count"]),
                cluster["total_views"],
                cluster["total_replies"],
                cluster["heat_score"],
                cluster.get("velocity_score", 1.0),
                cluster.get("commercial_score", 0.0),
                cluster.get("priority_score", cluster["heat_score"]),
                cluster["representative_title"],
                json.dumps(cluster["sample_topics"], ensure_ascii=False),
                status,
                expected_verdict,
                utc_now(),
            ),
        )
        self.conn.commit()
        cluster["status"] = status
        cluster["expected_verdict"] = expected_verdict

    def archive_stale_clusters(self, ecosystem: str, active_cluster_ids: Set[str]) -> int:
        protected = tuple(PROTECTED_CLUSTER_STATUSES)
        placeholders_protected = ",".join("?" for _ in protected)
        params: List[Any] = [
            ClusterStatus.ARCHIVED.value,
            utc_now(),
            ecosystem,
            ClusterStatus.ARCHIVED.value,
            ClusterStatus.IGNORED_NOISE.value,
            *protected,
        ]
        sql = f"""
            UPDATE clusters
            SET status = ?, updated_at = ?
            WHERE ecosystem = ?
              AND status NOT IN (?, ?, {placeholders_protected})
        """
        if active_cluster_ids:
            placeholders_active = ",".join("?" for _ in active_cluster_ids)
            sql += f" AND cluster_id NOT IN ({placeholders_active})"
            params.extend(active_cluster_ids)
        cursor = self.conn.execute(sql, params)
        self.conn.commit()
        return cursor.rowcount

    def get_cluster(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM clusters WHERE cluster_id = ?", (cluster_id,)).fetchone()
        if not row:
            return None
        cluster = dict(row)
        cluster["sample_topics"] = json.loads(cluster["sample_json"]) if cluster.get("sample_json") else []
        return cluster

    def list_clusters_for_eval(
        self,
        ecosystem: str,
        top_n: int = 8,
        golden_only: bool = False,
        sort_by: str = "priority",
        cluster_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if cluster_ids:
            placeholders = ",".join("?" for _ in cluster_ids)
            rows = self.conn.execute(f"SELECT * FROM clusters WHERE cluster_id IN ({placeholders})", cluster_ids).fetchall()
        elif golden_only:
            rows = self.conn.execute(
                """
                SELECT * FROM clusters
                WHERE ecosystem = ? AND status IN (?, ?, ?)
                ORDER BY priority_score DESC, heat_score DESC
                """,
                (
                    ecosystem,
                    ClusterStatus.GOLDEN_CASE.value,
                    ClusterStatus.REVENUE_VERIFIED.value,
                    ClusterStatus.MARKET_FAILED.value,
                ),
            ).fetchall()
        else:
            order_clause = {
                "priority": "priority_score DESC, commercial_score DESC, heat_score DESC",
                "commercial": "commercial_score DESC, priority_score DESC",
                "heat": "heat_score DESC",
            }.get(sort_by, "priority_score DESC, heat_score DESC")
            rows = self.conn.execute(
                f"""
                SELECT * FROM clusters
                WHERE ecosystem = ? AND status NOT IN (?, ?)
                ORDER BY {order_clause}
                LIMIT ?
                """,
                (ecosystem, ClusterStatus.IGNORED_NOISE.value, ClusterStatus.ARCHIVED.value, top_n),
            ).fetchall()

        clusters: List[Dict[str, Any]] = []
        for row in rows:
            cluster = dict(row)
            cluster["sample_topics"] = json.loads(cluster["sample_json"]) if cluster.get("sample_json") else []
            clusters.append(cluster)
        return clusters

    def update_cluster_status(
        self,
        cluster_id: str,
        status: str,
        expected_verdict: Optional[str] = None,
    ) -> None:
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

    # ==================== 评估、记忆与遥测 ====================

    def save_evaluation(self, evaluation: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO evaluations (
                cluster_id, ecosystem, commercial_plugin, technical_plugin,
                final_score, verdict_status, commercial_json, technical_json, evaluated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation["cluster_id"],
                evaluation["ecosystem"],
                evaluation["commercial_plugin"],
                evaluation["technical_plugin"],
                evaluation["final_score"],
                evaluation["verdict_status"],
                json.dumps(evaluation["commercial"], ensure_ascii=False),
                json.dumps(evaluation["technical"], ensure_ascii=False),
                utc_now(),
            ),
        )
        protected = tuple(PROTECTED_CLUSTER_STATUSES)
        placeholders = ",".join("?" for _ in protected)
        self.conn.execute(
            f"""
            UPDATE clusters SET status = ?, updated_at = ?
            WHERE cluster_id = ? AND status NOT IN ({placeholders})
            """,
            [ClusterStatus.EVALUATED.value, utc_now(), evaluation["cluster_id"], *protected],
        )
        self.conn.commit()

    def get_latest_evaluation(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM evaluations WHERE cluster_id = ? ORDER BY eval_id DESC LIMIT 1",
            (cluster_id,),
        ).fetchone()
        return dict(row) if row else None

    def save_calibration_memory(
        self,
        memory_id: str,
        memory_type: str,
        ecosystem: str,
        summary: str,
        lesson: str,
        vector: Optional[np.ndarray] = None,
        weight: float = 1.0,
        track: str = "both",
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO calibration_memory (
                mem_id, mem_type, track, ecosystem, summary, lesson, confidence_weight, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (memory_id, memory_type, track, ecosystem, summary, lesson, weight, utc_now()),
        )
        if vector is not None:
            self.save_embedding(memory_id, memory_type, vector)
        self.conn.commit()

    def list_calibration_memories(
        self,
        memory_ids: List[str],
        track: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not memory_ids:
            return []
        placeholders = ",".join("?" for _ in memory_ids)
        if track:
            rows = self.conn.execute(
                f"SELECT * FROM calibration_memory WHERE mem_id IN ({placeholders}) AND (track = ? OR track = 'both')",
                [*memory_ids, track],
            ).fetchall()
        else:
            rows = self.conn.execute(
                f"SELECT * FROM calibration_memory WHERE mem_id IN ({placeholders})",
                memory_ids,
            ).fetchall()
        memories = [dict(row) for row in rows]
        memories.sort(key=lambda item: float(item.get("confidence_weight", 1.0)), reverse=True)
        return memories

    def save_telemetry(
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
        if paid_conversions > 0 or revenue_usd > 0.0:
            outcome = TelemetryOutcome.REVENUE_VERIFIED.value
            cluster_status = ClusterStatus.REVENUE_VERIFIED.value
            expected_verdict: Optional[str] = "APPROVE"
        elif conclude_failed:
            outcome = TelemetryOutcome.MARKET_FAILED.value
            cluster_status = ClusterStatus.MARKET_FAILED.value
            expected_verdict = "REJECT"
        else:
            outcome = TelemetryOutcome.TESTING.value
            cluster_status = ClusterStatus.MVP_TESTING.value
            expected_verdict = None

        cursor = self.conn.execute(
            """
            INSERT INTO mvp_telemetry (
                cluster_id, mvp_name, target_url, clicks, leads, paid_conversions,
                revenue_usd, outcome, notes, reflected, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (cluster_id, mvp_name, target_url, clicks, leads, paid_conversions, revenue_usd, outcome, notes, utc_now()),
        )
        self.update_cluster_status(cluster_id, cluster_status, expected_verdict=expected_verdict)
        return {
            "telemetry_id": cursor.lastrowid,
            "cluster_id": cluster_id,
            "mvp_name": mvp_name,
            "clicks": clicks,
            "leads": leads,
            "paid_conversions": paid_conversions,
            "revenue_usd": revenue_usd,
            "outcome": outcome,
            "notes": notes,
        }

    def mark_telemetry_reflected(self, telemetry_id: int) -> None:
        self.conn.execute("UPDATE mvp_telemetry SET reflected = 1 WHERE telemetry_id = ?", (telemetry_id,))
        self.conn.commit()

    def get_dashboard_stats(self) -> Dict[str, Any]:
        signals = [
            dict(row)
            for row in self.conn.execute(
                "SELECT ecosystem, signal_type, COUNT(*) AS count FROM raw_signals GROUP BY ecosystem, signal_type"
            ).fetchall()
        ]
        clusters = [
            dict(row)
            for row in self.conn.execute(
                "SELECT ecosystem, status, COUNT(*) AS count FROM clusters WHERE status != ? GROUP BY ecosystem, status",
                (ClusterStatus.ARCHIVED.value,),
            ).fetchall()
        ]
        top_candidates = [
            dict(row)
            for row in self.conn.execute(
                """
                SELECT evals.cluster_id, evals.ecosystem, evals.final_score, evals.verdict_status,
                       evals.commercial_plugin, evals.technical_plugin,
                       clusters.representative_title, clusters.status
                FROM evaluations AS evals
                JOIN (
                    SELECT cluster_id, MAX(eval_id) AS max_id FROM evaluations GROUP BY cluster_id
                ) AS latest ON evals.eval_id = latest.max_id
                JOIN clusters ON evals.cluster_id = clusters.cluster_id
                WHERE evals.verdict_status = ? AND clusters.status != ?
                ORDER BY evals.final_score DESC
                LIMIT 10
                """,
                (VerdictStatus.CANDIDATE_MVP.value, ClusterStatus.ARCHIVED.value),
            ).fetchall()
        ]
        telemetry = dict(
            self.conn.execute(
                """
                SELECT COUNT(*) AS total_records,
                       COALESCE(SUM(clicks), 0) AS total_clicks,
                       COALESCE(SUM(leads), 0) AS total_leads,
                       COALESCE(SUM(paid_conversions), 0) AS total_paid,
                       COALESCE(SUM(revenue_usd), 0.0) AS total_revenue_usd,
                       COALESCE(SUM(CASE WHEN outcome = ? THEN 1 ELSE 0 END), 0) AS wins,
                       COALESCE(SUM(CASE WHEN outcome = ? THEN 1 ELSE 0 END), 0) AS failures
                FROM mvp_telemetry
                """,
                (TelemetryOutcome.REVENUE_VERIFIED.value, TelemetryOutcome.MARKET_FAILED.value),
            ).fetchone()
        )
        memories = [
            dict(row)
            for row in self.conn.execute(
                "SELECT mem_type, track, COUNT(*) AS count FROM calibration_memory GROUP BY mem_type, track"
            ).fetchall()
        ]
        return {
            "signals": signals,
            "clusters": clusters,
            "top_candidates": top_candidates,
            "telemetry": telemetry,
            "memories": memories,
        }
