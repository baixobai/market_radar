import time
import hashlib
import math
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from openai import OpenAI
from core.storage import RadarStorage


def _parse_created_age_days(ts: Optional[str], now: datetime) -> Optional[float]:
    if not ts:
        return None
    try:
        cleaned = ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.25, (now - dt).total_seconds() / 86400.0)
    except Exception:
        return None


def compute_velocity_score(items: List[Dict[str, Any]], now: Optional[datetime] = None) -> float:
    """基于时间新鲜度与互动增速计算需求动量（近期高活跃痛点得分高于陈年旧帖）"""
    now = now or datetime.now(timezone.utc)
    momentum = 0.0
    for item in items:
        engagement = 1.0 + item.get("replies", 0) * 3.0 + item.get("likes", 0) * 2.0 + math.log1p(max(0, item.get("views", 0)))
        age_days = _parse_created_age_days(item.get("created_at"), now)
        if age_days is not None:
            # 30 天半衰期新鲜度加权，防止两年前的老帖主导当前动量
            freshness = math.pow(0.5, age_days / 30.0)
            momentum += (engagement / math.pow(age_days + 1.0, 0.35)) * (0.35 + 0.65 * freshness)
        else:
            momentum += engagement * 0.25
    return round(momentum, 2)


class SemanticClusterEngine:
    """L2 语义归因与增量聚类引擎（带向量缓存、跨轮次 ID 稳定对齐与负样本噪点屏蔽）"""

    def __init__(self, storage: RadarStorage, client: OpenAI, embedding_model: str = "qwen3.7-text-embedding"):
        self.storage = storage
        self.client = client
        self.embedding_model = embedding_model

    def embed_texts_cached(
        self,
        item_ids: List[str],
        texts: List[str],
        item_type: str = "SIGNAL",
        batch_size: int = 10,
    ) -> np.ndarray:
        """优先读取本地 SQLite Float32 向量缓存，仅对未缓存条目调用 Embedding API"""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vecs: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        for idx, iid in enumerate(item_ids):
            cached = self.storage.get_embedding(iid)
            if cached is not None:
                vecs[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(texts[idx][:2000] if texts[idx].strip() else "empty")

        for i in range(0, len(missing_texts), batch_size):
            batch = missing_texts[i:i + batch_size]
            batch_idx = missing_indices[i:i + batch_size]
            resp = self.client.embeddings.create(
                model=self.embedding_model,
                input=batch,
                dimensions=1024,
                encoding_format="float",
            )
            sorted_data = sorted(resp.data, key=lambda x: x.index)
            for local_i, item in enumerate(sorted_data):
                orig_idx = batch_idx[local_i]
                v = np.array(item.embedding, dtype=np.float32)
                norm = np.linalg.norm(v)
                if norm > 0:
                    v = v / norm
                vecs[orig_idx] = v
                self.storage.save_embedding(item_ids[orig_idx], item_type, v)
            if i + batch_size < len(missing_texts):
                time.sleep(0.12)

        return np.vstack([v for v in vecs if v is not None])

    def cluster_ecosystem(
        self,
        ecosystem: str,
        distance_threshold: float = 1.05,
        noise_sim_cutoff: float = 0.88,
        cluster_match_cutoff: float = 0.85,
    ) -> List[Dict[str, Any]]:
        """对指定生态的信号执行语义聚类，保持历史 cluster_id 连续性并屏蔽噪点"""
        rows = self.storage.conn.execute(
            "SELECT * FROM raw_signals WHERE ecosystem = ? AND signal_type = 'PAIN'",
            (ecosystem,),
        ).fetchall()
        signals = [dict(r) for r in rows]
        if not signals:
            return []

        ids = [s["signal_id"] for s in signals]
        corpus = [f"{s['title']} | {s['content']}" for s in signals]
        embeddings = self.embed_texts_cached(ids, corpus, item_type="SIGNAL")

        if len(signals) == 1:
            labels = [0]
        else:
            clustering = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=distance_threshold,
                metric="euclidean",
                linkage="ward",
            )
            labels = clustering.fit_predict(embeddings)

        grouped: Dict[int, List[int]] = {}
        for idx, lbl in enumerate(labels):
            grouped.setdefault(int(lbl), []).append(idx)

        now = datetime.now(timezone.utc)
        assigned_cluster_ids: set[str] = set()
        clusters_out: List[Dict[str, Any]] = []

        # 优先按规模与浏览排序处理簇，确保大簇优先认领历史 cluster_id
        ordered_groups = sorted(
            grouped.values(),
            key=lambda idxs: (len(idxs), sum(signals[i]["views"] for i in idxs)),
            reverse=True,
        )

        for member_indices in ordered_groups:
            items = [signals[i] for i in member_indices]
            items.sort(key=lambda x: x["views"], reverse=True)

            centroid = np.mean(embeddings[member_indices], axis=0)
            cnorm = np.linalg.norm(centroid)
            if cnorm > 0:
                centroid = centroid / cnorm

            # 跨轮次稳定 cluster_id：优先通过质心相似度认领已有簇，防止换了最高浏览帖导致历史关联断裂
            matched_cid = self.storage.find_matching_cluster_id(
                ecosystem=ecosystem,
                centroid=centroid,
                min_sim=cluster_match_cutoff,
                exclude_ids=assigned_cluster_ids,
            )
            if matched_cid:
                cid = matched_cid
            else:
                lead_id = items[0]["signal_id"]
                cid = f"clu_{ecosystem.lower()}_{hashlib.sha256(lead_id.encode()).hexdigest()[:10]}"
            assigned_cluster_ids.add(cid)

            self.storage.save_embedding(cid, "CLUSTER", centroid)
            self.storage.bind_signals_to_cluster([it["signal_id"] for it in items], cid)

            # L2 前置噪点引力场检查：若与已标记的 NOISE 中心高度相似，直接静默拦截
            noise_hits = self.storage.search_similar(centroid, item_type="NOISE", top_k=1, min_sim=noise_sim_cutoff)
            status = "IGNORED_NOISE" if noise_hits else "PENDING_EVAL"

            total_views = sum(i["views"] for i in items)
            total_replies = sum(i["replies"] for i in items)
            velocity_score = compute_velocity_score(items, now=now)
            heat_score = round(len(items) * 40 + (total_views * 0.04) + (total_replies * 5) + velocity_score * 2.0, 1)

            cluster_record = {
                "cluster_id": cid,
                "ecosystem": ecosystem,
                "topic_count": len(items),
                "total_views": total_views,
                "total_replies": total_replies,
                "heat_score": heat_score,
                "velocity_score": velocity_score,
                "representative_title": items[0]["title"],
                "sample_topics": items[:5],
                "status": status,
            }
            self.storage.save_cluster(cluster_record)
            if cluster_record["status"] != "IGNORED_NOISE":
                clusters_out.append(cluster_record)

        clusters_out.sort(key=lambda x: x["heat_score"], reverse=True)
        return clusters_out
