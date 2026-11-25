from __future__ import annotations

import sqlite3
from typing import List, Optional, Tuple

import numpy as np

from core.storage.database import utc_now


class VectorStore:
    """基于 SQLite Float32 BLOB 与内存矩阵点积的轻量化向量检索引擎。"""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def save_embedding(self, item_id: str, item_type: str, vector: np.ndarray) -> None:
        vector32 = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vector32))
        if norm > 0:
            vector32 = vector32 / norm
        self.conn.execute(
            """
            INSERT OR REPLACE INTO embeddings (item_id, item_type, vec_blob, dim, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (item_id, item_type, vector32.tobytes(), len(vector32), utc_now()),
        )
        self.conn.commit()

    def get_embedding(self, item_id: str) -> Optional[np.ndarray]:
        row = self.conn.execute(
            "SELECT vec_blob FROM embeddings WHERE item_id = ?",
            (item_id,),
        ).fetchone()
        if not row:
            return None
        return np.frombuffer(row["vec_blob"], dtype=np.float32).copy()

    def search_similar(
        self,
        query_vector: np.ndarray,
        item_type: str,
        top_k: int = 3,
        min_similarity: float = 0.65,
        allowed_ids: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """计算单位向量的内存余弦相似度并返回达到阈值的 Top-K (item_id, similarity)。"""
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

        query = np.asarray(query_vector, dtype=np.float32)
        query_norm = float(np.linalg.norm(query))
        if query_norm > 0:
            query = query / query_norm

        item_ids = [row["item_id"] for row in rows]
        matrix = np.vstack([np.frombuffer(row["vec_blob"], dtype=np.float32) for row in rows])
        similarities = matrix @ query
        ranked_indices = np.argsort(-similarities)

        results: List[Tuple[str, float]] = []
        for index in ranked_indices[:top_k]:
            similarity = float(similarities[index])
            if similarity >= min_similarity:
                results.append((item_ids[int(index)], similarity))
        return results
