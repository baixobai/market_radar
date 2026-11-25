from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, List, Optional, Set

import numpy as np

from core.common.schema import ClusterStatus, EmbeddingType, PROTECTED_CLUSTER_STATUSES
from core.storage.database import utc_now
from core.storage.vectors import VectorStore


class ClusterStore:
    """需求簇状态机仓储：支持质心 ID 继承、受保护状态防覆写与旧孤儿簇归档。"""

    def __init__(self, conn: sqlite3.Connection, vectors: VectorStore) -> None:
        self.conn = conn
        self.vectors = vectors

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
        matches = self.vectors.search_similar(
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
