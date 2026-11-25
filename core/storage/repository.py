from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from core.common.config import DEFAULT_DB_PATH
from core.storage.cluster_store import ClusterStore
from core.storage.database import SQLiteDatabase
from core.storage.feedback_store import FeedbackStore
from core.storage.signal_store import SignalStore
from core.storage.vectors import VectorStore


class RadarRepository:
    """统一领域仓储门面（Facade）：组合连接、向量、信号、聚类与反馈子仓储。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db = SQLiteDatabase(db_path=db_path)
        self.conn = self.db.conn
        self.vectors = VectorStore(self.conn)
        self.signals = SignalStore(self.conn)
        self.clusters = ClusterStore(self.conn, self.vectors)
        self.feedback = FeedbackStore(self.conn, self.vectors, self.clusters)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> RadarRepository:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # -------------------- 向量委托 --------------------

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

    # -------------------- 信号委托 --------------------

    def upsert_signal(self, signal: Dict[str, Any]) -> bool:
        return self.signals.upsert_signal(signal)

    def list_signals_for_screening(self, ecosystem: str, force_rescreen: bool = False) -> List[Dict[str, Any]]:
        return self.signals.list_signals_for_screening(ecosystem, force_rescreen)

    def save_signal_screening(
        self,
        signal_id: str,
        signal_type: str,
        confidence: float,
        triage_score: float,
        triage_data: Dict[str, Any],
    ) -> None:
        self.signals.save_signal_screening(signal_id, signal_type, confidence, triage_score, triage_data)

    def list_signals_by_type(self, ecosystem: str, signal_type: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        return self.signals.list_signals_by_type(ecosystem, signal_type, limit)

    def update_signal_content(self, signal_id: str, content: str, author_hint: str = "") -> None:
        self.signals.update_signal_content(signal_id, content, author_hint)

    def get_enriched_signal_ids(self, ecosystem: str, min_content_length: int = 350) -> Set[str]:
        return self.signals.get_enriched_signal_ids(ecosystem, min_content_length)

    def count_signals_by_type(self, ecosystem: str, signal_type: str) -> int:
        return self.signals.count_signals_by_type(ecosystem, signal_type)

    def bind_signals_to_cluster(self, signal_ids: List[str], cluster_id: str) -> None:
        self.signals.bind_signals_to_cluster(signal_ids, cluster_id)

    # -------------------- 聚类委托 --------------------

    def find_matching_cluster_id(
        self,
        ecosystem: str,
        centroid: np.ndarray,
        min_similarity: float = 0.85,
        excluded_ids: Optional[Set[str]] = None,
    ) -> Optional[str]:
        return self.clusters.find_matching_cluster_id(ecosystem, centroid, min_similarity, excluded_ids)

    def save_cluster(self, cluster: Dict[str, Any]) -> None:
        self.clusters.save_cluster(cluster)

    def archive_stale_clusters(self, ecosystem: str, active_cluster_ids: Set[str]) -> int:
        return self.clusters.archive_stale_clusters(ecosystem, active_cluster_ids)

    def get_cluster(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        return self.clusters.get_cluster(cluster_id)

    def list_clusters_for_eval(
        self,
        ecosystem: str,
        top_n: int = 8,
        golden_only: bool = False,
        sort_by: str = "priority",
        cluster_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        return self.clusters.list_clusters_for_eval(ecosystem, top_n, golden_only, sort_by, cluster_ids)

    def update_cluster_status(
        self,
        cluster_id: str,
        status: str,
        expected_verdict: Optional[str] = None,
    ) -> None:
        self.clusters.update_cluster_status(cluster_id, status, expected_verdict)

    # -------------------- 评估、记忆与遥测委托 --------------------

    def save_evaluation(self, evaluation: Dict[str, Any]) -> None:
        self.feedback.save_evaluation(evaluation)

    def get_latest_evaluation(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        return self.feedback.get_latest_evaluation(cluster_id)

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
        self.feedback.save_calibration_memory(memory_id, memory_type, ecosystem, summary, lesson, vector, weight, track)

    def list_calibration_memories(
        self,
        memory_ids: List[str],
        track: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self.feedback.list_calibration_memories(memory_ids, track)

    def save_telemetry(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.feedback.save_telemetry(*args, **kwargs)

    def mark_telemetry_reflected(self, telemetry_id: int) -> None:
        self.feedback.mark_telemetry_reflected(telemetry_id)

    def get_dashboard_stats(self) -> Dict[str, Any]:
        return self.feedback.get_dashboard_stats()
