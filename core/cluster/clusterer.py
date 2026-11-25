from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

import numpy as np
from openai import OpenAI
from sklearn.cluster import AgglomerativeClustering

from core.cluster.metrics import (
    compute_commercial_score,
    compute_heat_score,
    compute_priority_score,
    compute_velocity,
    count_unique_authors,
)
from core.common.schema import ClusterStatus, EmbeddingType, SignalType
from core.storage.repository import RadarRepository

NOISE_SIMILARITY_CUTOFF = 0.88
CLUSTER_MATCH_CUTOFF = 0.85


class SemanticClusterer:
    """阶段 2 语义归因与纯净聚类引擎（向量缓存、质心 ID 继承、噪点屏蔽与旧簇归档）。"""

    def __init__(
        self,
        repository: RadarRepository,
        openai_client: OpenAI,
        embedding_model: str = "qwen3.7-text-embedding",
    ) -> None:
        self.repository = repository
        self.openai_client = openai_client
        self.embedding_model = embedding_model

    def embed_texts_cached(
        self,
        item_ids: List[str],
        texts: List[str],
        item_type: str = EmbeddingType.SIGNAL.value,
        batch_size: int = 10,
    ) -> np.ndarray:
        """优先读取本地 SQLite Float32 缓存，仅对缺失条目调用 Embedding API。"""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        for index, item_id in enumerate(item_ids):
            cached = self.repository.get_embedding(item_id)
            if cached is not None:
                vectors[index] = cached
            else:
                missing_indices.append(index)
                text_value = texts[index][:2000] if texts[index].strip() else "empty"
                missing_texts.append(text_value)

        for start in range(0, len(missing_texts), batch_size):
            batch_texts = missing_texts[start:start + batch_size]
            batch_indices = missing_indices[start:start + batch_size]
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=batch_texts,
                dimensions=1024,
                encoding_format="float",
            )
            sorted_data = sorted(response.data, key=lambda item: item.index)
            for local_index, item in enumerate(sorted_data):
                original_index = batch_indices[local_index]
                vector = np.array(item.embedding, dtype=np.float32)
                norm = float(np.linalg.norm(vector))
                if norm > 0:
                    vector = vector / norm
                vectors[original_index] = vector
                self.repository.save_embedding(item_ids[original_index], item_type, vector)
            if start + batch_size < len(missing_texts):
                time.sleep(0.12)

        return np.vstack([vector for vector in vectors if vector is not None])

    def _compute_centroid(self, embeddings: np.ndarray, member_indices: List[int]) -> np.ndarray:
        centroid = np.mean(embeddings[member_indices], axis=0)
        norm = float(np.linalg.norm(centroid))
        return centroid / norm if norm > 0 else centroid

    def cluster_ecosystem(
        self,
        ecosystem: str,
        distance_threshold: float = 1.05,
        noise_cutoff: float = NOISE_SIMILARITY_CUTOFF,
        match_cutoff: float = CLUSTER_MATCH_CUTOFF,
    ) -> List[Dict[str, Any]]:
        """仅对已分诊的 PAIN 信号聚类，保持历史 cluster_id 连续性并自动归档过期孤儿簇。"""
        signals = self.repository.list_signals_by_type(ecosystem, SignalType.PAIN.value)
        if not signals:
            raw_count = self.repository.count_signals_by_type(ecosystem, SignalType.RAW.value)
            if raw_count > 0:
                print(
                    f"[Cluster] {ecosystem}: 检测到 {raw_count} 条未分诊 RAW 信号，尚未发现 PAIN 信号。"
                    f"请先运行 `run.py ingest --ecosystem {ecosystem}` 或 `run.py screen --ecosystem {ecosystem}`。"
                )
            return []

        signal_ids = [signal["signal_id"] for signal in signals]
        corpus = [f"{signal['title']} | {signal['content']}" for signal in signals]
        embeddings = self.embed_texts_cached(signal_ids, corpus, item_type=EmbeddingType.SIGNAL.value)

        if len(signals) == 1:
            labels = [0]
        else:
            model = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=distance_threshold,
                metric="euclidean",
                linkage="ward",
            )
            labels = model.fit_predict(embeddings)

        grouped: Dict[int, List[int]] = {}
        for index, label in enumerate(labels):
            grouped.setdefault(int(label), []).append(index)

        ordered_groups = sorted(
            grouped.values(),
            key=lambda indices: (len(indices), sum(signals[idx]["views"] for idx in indices)),
            reverse=True,
        )

        now = datetime.now(timezone.utc)
        assigned_cluster_ids: Set[str] = set()
        active_clusters: List[Dict[str, Any]] = []

        for member_indices in ordered_groups:
            members = [signals[idx] for idx in member_indices]
            members.sort(
                key=lambda item: (float(item.get("triage_score") or 0.0), int(item.get("views", 0))),
                reverse=True,
            )
            centroid = self._compute_centroid(embeddings, member_indices)

            matched_id = self.repository.find_matching_cluster_id(
                ecosystem=ecosystem,
                centroid=centroid,
                min_similarity=match_cutoff,
                excluded_ids=assigned_cluster_ids,
            )
            if matched_id:
                cluster_id = matched_id
            else:
                lead_digest = hashlib.sha256(members[0]["signal_id"].encode("utf-8")).hexdigest()[:10]
                cluster_id = f"clu_{ecosystem.lower()}_{lead_digest}"
            assigned_cluster_ids.add(cluster_id)

            self.repository.save_embedding(cluster_id, EmbeddingType.CLUSTER.value, centroid)
            self.repository.bind_signals_to_cluster([item["signal_id"] for item in members], cluster_id)

            noise_matches = self.repository.search_similar(
                query_vector=centroid,
                item_type=EmbeddingType.NOISE.value,
                top_k=1,
                min_similarity=noise_cutoff,
            )
            status = (
                ClusterStatus.IGNORED_NOISE.value
                if noise_matches
                else ClusterStatus.PENDING_EVAL.value
            )

            total_views = sum(int(item["views"]) for item in members)
            total_replies = sum(int(item["replies"]) for item in members)
            unique_authors = count_unique_authors(members)
            velocity = compute_velocity(members, now=now)
            heat_score = compute_heat_score(unique_authors, total_views, total_replies, velocity)
            commercial_score = compute_commercial_score(members, unique_authors=unique_authors)
            priority_score = compute_priority_score(commercial_score, heat_score, velocity)

            cluster_record = {
                "cluster_id": cluster_id,
                "ecosystem": ecosystem,
                "topic_count": len(members),
                "unique_authors": unique_authors,
                "total_views": total_views,
                "total_replies": total_replies,
                "heat_score": heat_score,
                "velocity_score": velocity,
                "commercial_score": commercial_score,
                "priority_score": priority_score,
                "representative_title": members[0]["title"],
                "sample_topics": members[:5],
                "status": status,
            }
            self.repository.save_cluster(cluster_record)
            if cluster_record["status"] != ClusterStatus.IGNORED_NOISE.value:
                active_clusters.append(cluster_record)

        archived_count = self.repository.archive_stale_clusters(ecosystem, assigned_cluster_ids)
        if archived_count > 0:
            print(f"  [Cluster] {ecosystem}: 已归档 {archived_count} 个过期孤儿簇")

        active_clusters.sort(
            key=lambda item: (item["priority_score"], item["commercial_score"], item["heat_score"]),
            reverse=True,
        )
        return active_clusters
