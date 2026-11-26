from __future__ import annotations

import hashlib
import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

import numpy as np
from openai import OpenAI
from sklearn.cluster import AgglomerativeClustering

from core.common.schema import ClusterStatus, EmbeddingType, SignalType
from core.storage.repository import RadarRepository

NOISE_SIMILARITY_CUTOFF = 0.88
CLUSTER_MATCH_CUTOFF = 0.85


# ==================== 纯数学跨语言统计指标（零关键词正则） ====================

def _parse_age_days(timestamp: Optional[str], now: datetime) -> Optional[float]:
    if not timestamp:
        return None
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.25, (now - parsed).total_seconds() / 86400.0)
    except Exception:
        return None


def count_unique_authors(signals: List[Dict[str, Any]]) -> int:
    """统计簇内独立发帖作者数，防止单人连续发问制造“群体共振”假象。"""
    known_authors = {
        str(item.get("author_hint") or "").strip().lower()
        for item in signals
        if str(item.get("author_hint") or "").strip()
    }
    anonymous_count = sum(1 for item in signals if not str(item.get("author_hint") or "").strip())
    return max(1, len(known_authors) + anonymous_count)


def compute_velocity(signals: List[Dict[str, Any]], now: Optional[datetime] = None) -> float:
    """基于 30 天半衰期新鲜度与独立作者去重计算需求动量。"""
    current_time = now or datetime.now(timezone.utc)
    best_by_author: Dict[str, Dict[str, Any]] = {}
    for index, item in enumerate(signals):
        author_key = str(item.get("author_hint") or "").strip().lower() or f"__anon_{index}"
        existing = best_by_author.get(author_key)
        item_weight = int(item.get("views", 0)) + int(item.get("replies", 0)) * 30
        prev_weight = (
            int(existing.get("views", 0)) + int(existing.get("replies", 0)) * 30
            if existing is not None
            else -1
        )
        if item_weight > prev_weight:
            best_by_author[author_key] = item

    momentum = 0.0
    for item in best_by_author.values():
        engagement = (
            1.0
            + int(item.get("replies", 0)) * 3.0
            + int(item.get("likes", 0)) * 2.0
            + math.log1p(max(0, int(item.get("views", 0))))
        )
        age_days = _parse_age_days(item.get("created_at"), current_time)
        if age_days is not None:
            freshness = math.pow(0.5, age_days / 30.0)
            momentum += (engagement / math.pow(age_days + 1.0, 0.35)) * (0.35 + 0.65 * freshness)
        else:
            momentum += engagement * 0.25
    return round(momentum, 2)


def compute_reply_density(signals: List[Dict[str, Any]]) -> float:
    total_views = sum(max(0, int(item.get("views", 0))) for item in signals)
    total_replies = sum(max(0, int(item.get("replies", 0))) for item in signals)
    return round(total_replies / max(50.0, float(total_views)), 4)


def compute_commercial_score(signals: List[Dict[str, Any]], unique_authors: int) -> float:
    """纯数学商业优先级聚合：Decision Model 分诊分 × 讨论密度 × 独立作者系数。"""
    total_replies = sum(max(0, int(item.get("replies", 0))) for item in signals)
    reply_density = compute_reply_density(signals)
    density_bonus = min(35.0, reply_density * 260.0) if total_replies >= 5 else 0.0
    author_factor = 0.75 if unique_authors <= 1 else min(1.35, 0.9 + 0.12 * math.log1p(unique_authors))

    triage_scores = [float(item["triage_score"]) for item in signals if item.get("triage_score") is not None]
    if triage_scores:
        avg_triage = sum(triage_scores) / len(triage_scores)
        max_triage = max(triage_scores)
        base_score = (avg_triage * 0.6 + max_triage * 0.4) * 1.15 + density_bonus * 0.6
    else:
        base_score = 25.0 + density_bonus
    return round(max(0.0, base_score * author_factor), 2)


def compute_heat_score(unique_authors: int, total_views: int, total_replies: int, velocity: float) -> float:
    return round(unique_authors * 40.0 + total_views * 0.04 + total_replies * 5.0 + velocity * 2.0, 1)


def compute_priority_score(commercial_score: float, heat_score: float, velocity: float) -> float:
    normalized_heat = math.log10(max(10.0, heat_score) + 10.0) * 35.0
    normalized_velocity = min(40.0, math.sqrt(max(0.0, velocity)) * 3.0)
    return round(commercial_score * 1.15 + normalized_heat * 0.45 + normalized_velocity * 0.4, 2)


# ==================== 语义归因与纯净聚类引擎 ====================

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
                missing_texts.append(texts[index][:2000] if texts[index].strip() else "empty")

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
                    f"[Cluster] {ecosystem}: 检测到 {raw_count} 条未分诊 RAW 信号，请先运行 "
                    f"`run.py ingest --ecosystem {ecosystem}` 或 `run.py screen --ecosystem {ecosystem}`。"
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
            status = ClusterStatus.IGNORED_NOISE.value if noise_matches else ClusterStatus.PENDING_EVAL.value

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
