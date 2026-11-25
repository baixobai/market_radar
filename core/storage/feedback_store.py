from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, List, Optional

import numpy as np

from core.common.schema import (
    ClusterStatus,
    PROTECTED_CLUSTER_STATUSES,
    TelemetryOutcome,
    VerdictStatus,
)
from core.storage.cluster_store import ClusterStore
from core.storage.database import utc_now
from core.storage.vectors import VectorStore


class FeedbackStore:
    """评估记录、轨道隔离校准记忆库、L5 市场遥测与全局看板仓储。"""

    def __init__(self, conn: sqlite3.Connection, vectors: VectorStore, clusters: ClusterStore) -> None:
        self.conn = conn
        self.vectors = vectors
        self.clusters = clusters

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
            self.vectors.save_embedding(memory_id, memory_type, vector)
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
        self.clusters.update_cluster_status(cluster_id, cluster_status, expected_verdict=expected_verdict)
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
