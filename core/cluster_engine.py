import os
import time
import hashlib
from typing import List, Dict, Any
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from openai import OpenAI
from core.storage import RadarStorage


class SemanticClusterEngine:
    """L2 语义归因与增量聚类引擎（带向量缓存与负样本噪点屏蔽）"""

    def __init__(self, storage: RadarStorage, client: OpenAI, embedding_model: str = "qwen3.7-text-embedding"):
        self.storage = storage
        self.client = client
        self.embedding_model = embedding_model

    def embed_texts_cached(self, item_ids: List[str], texts: List[str], item_type: str = "SIGNAL", batch_size: int = 10) -> np.ndarray:
        """优先读取本地 SQLite Float32 向量缓存，仅对未缓存条目调用百炼 Embedding API"""
        vecs: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_indices = []
        missing_texts = []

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
                encoding_format="float"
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
            time.sleep(0.12)

        return np.vstack(vecs)

    def cluster_ecosystem(self, ecosystem: str, distance_threshold: float = 1.05, noise_sim_cutoff: float = 0.88) -> List[Dict[str, Any]]:
        """对指定生态的信号执行语义聚类，并自动屏蔽命中负样本黑名单簇的噪点"""
        rows = self.storage.conn.execute(
            "SELECT * FROM raw_signals WHERE ecosystem = ? AND signal_type = 'PAIN'",
            (ecosystem,)
        ).fetchall()
        signals = [dict(r) for r in rows]
        if len(signals) < 2:
            return []

        ids = [s["signal_id"] for s in signals]
        corpus = [f"{s['title']} | {s['content']}" for s in signals]
        embeddings = self.embed_texts_cached(ids, corpus, item_type="SIGNAL")

        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="euclidean",
            linkage="ward"
        )
        labels = clustering.fit_predict(embeddings)

        grouped: Dict[int, List[int]] = {}
        for idx, lbl in enumerate(labels):
            grouped.setdefault(int(lbl), []).append(idx)

        clusters_out = []
        for lbl, member_indices in grouped.items():
            items = [signals[i] for i in member_indices]
            items.sort(key=lambda x: x["views"], reverse=True)

            # 计算簇中心向量
            centroid = np.mean(embeddings[member_indices], axis=0)
            cnorm = np.linalg.norm(centroid)
            if cnorm > 0:
                centroid = centroid / cnorm

            # 稳定 cluster_id（基于主帖 ID 哈希，确保多次重跑可关联历史状态）
            lead_id = items[0]["signal_id"]
            cid = f"clu_{ecosystem.lower()}_{hashlib.sha256(lead_id.encode()).hexdigest()[:10]}"
            self.storage.save_embedding(cid, "CLUSTER", centroid)

            # L2 前置噪点引力场检查：若与已标记的 NOISE 中心高度相似，直接静默拦截
            noise_hits = self.storage.search_similar(centroid, item_type="NOISE", top_k=1, min_sim=noise_sim_cutoff)
            status = "IGNORED_NOISE" if noise_hits else "PENDING_EVAL"

            total_views = sum(i["views"] for i in items)
            total_replies = sum(i["replies"] for i in items)
            heat_score = round(len(items) * 40 + (total_views * 0.04) + (total_replies * 5), 1)

            cluster_record = {
                "cluster_id": cid,
                "ecosystem": ecosystem,
                "topic_count": len(items),
                "total_views": total_views,
                "total_replies": total_replies,
                "heat_score": heat_score,
                "velocity_score": round(len(items) / max(1.0, (total_views / 1000.0)), 2),
                "representative_title": items[0]["title"],
                "sample_topics": items[:5],
                "status": status
            }
            self.storage.save_cluster(cluster_record)
            if status != "IGNORED_NOISE":
                clusters_out.append(cluster_record)

        clusters_out.sort(key=lambda x: x["heat_score"], reverse=True)
        return clusters_out
