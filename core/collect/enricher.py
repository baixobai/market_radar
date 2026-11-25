from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Set, Tuple

from core.common.http import HttpClient, clean_html_to_text
from core.common.schema import SignalEvent


@dataclass
class ThreadReply:
    """跨平台统一的回复抽象（Discourse / GitHub / Reddit / 评论区通用）。"""

    author: str
    likes: int
    text: str


DetailFetcher = Callable[[SignalEvent, HttpClient], Tuple[str, List[ThreadReply]]]


def format_enriched_content(
    body: str,
    replies: Sequence[ThreadReply],
    max_replies: int = 3,
    max_body_chars: int = 900,
    max_reply_chars: int = 320,
    max_total_chars: int = 2000,
) -> str:
    """将任意平台的【主帖正文 + 回复列表】按赞数编排为统一高信息密度文本。"""
    parts: List[str] = []
    cleaned_body = clean_html_to_text(body)
    if cleaned_body:
        parts.append(f"[主帖正文] {cleaned_body[:max_body_chars]}")

    valid_replies = [
        ThreadReply(
            author=(reply.author or "user").strip(),
            likes=max(0, int(reply.likes or 0)),
            text=clean_html_to_text(reply.text),
        )
        for reply in replies
    ]
    valid_replies = [reply for reply in valid_replies if len(reply.text) >= 12]
    valid_replies.sort(key=lambda reply: (reply.likes, len(reply.text)), reverse=True)

    top_replies = valid_replies[:max_replies]
    if top_replies:
        reply_lines = [
            f"({index}) [赞:{reply.likes}|@{reply.author}] "
            f"{reply.text[:max_reply_chars].replace(chr(10), ' ')}"
            for index, reply in enumerate(top_replies, 1)
        ]
        parts.append("[高赞回复] " + " || ".join(reply_lines))

    return "\n".join(parts).strip()[:max_total_chars]


def compute_engagement_rank(signal: SignalEvent) -> float:
    """跨平台通用的互动排名指标，用于未分诊时的默认补抓排序。"""
    return float(signal.views) + float(signal.replies) * 40.0 + float(signal.likes) * 60.0


def enrich_top_signals(
    events: List[SignalEvent],
    detail_fetcher: DetailFetcher,
    http_client: HttpClient,
    top_n: int = 20,
    max_replies: int = 3,
    skip_ids: Optional[Set[str]] = None,
    preserve_order: bool = False,
) -> int:
    """
    通用精选深度补抓调度器：
    仅对前 top_n 且未跳过的信号调用平台 detail_fetcher，并回填标准化正文与高赞回复。
    当 preserve_order=True 时沿用调用方已排好的优先级顺序（如按 Decision Model 分诊分排序）。
    """
    if top_n <= 0 or not events:
        return 0

    skipped = skip_ids or set()
    candidates = [event for event in events if event.signal_id not in skipped]
    if not preserve_order:
        candidates.sort(key=compute_engagement_rank, reverse=True)

    enriched_count = 0
    for event in candidates[:top_n]:
        try:
            body, replies = detail_fetcher(event, http_client)
            formatted = format_enriched_content(
                body=body or event.content,
                replies=replies,
                max_replies=max_replies,
            )
            if formatted and len(formatted) > len(event.content):
                event.content = formatted
                enriched_count += 1
        except Exception as error:
            print(f"  [Enrich] 跳过异常 {event.signal_id}: {error}")
    return enriched_count
