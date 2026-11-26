from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, List, Optional, Set

from core.common.schema import SignalType
from core.storage.database import utc_now


class SignalStore:
    """原始信号持久化仓储：去重写入、分诊状态更新、正文补抓追踪与簇绑定。"""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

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
