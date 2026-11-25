from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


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
    """跨语言、零词表的同行共鸣密度指标（replies / views）。"""
    total_views = sum(max(0, int(item.get("views", 0))) for item in signals)
    total_replies = sum(max(0, int(item.get("replies", 0))) for item in signals)
    return round(total_replies / max(50.0, float(total_views)), 4)


def compute_commercial_score(signals: List[Dict[str, Any]], unique_authors: int) -> float:
    """
    零硬编码关键词正则的纯数学商业优先级聚合：
    - 优先聚合 Decision Model 产出的单帖语义分诊分 triage_score（均值 60% + 峰值 40%）；
    - 叠加讨论密度奖励（replies / views）与独立作者覆盖系数。
    """
    total_replies = sum(max(0, int(item.get("replies", 0))) for item in signals)
    reply_density = compute_reply_density(signals)
    density_bonus = min(35.0, reply_density * 260.0) if total_replies >= 5 else 0.0
    author_factor = 0.75 if unique_authors <= 1 else min(1.35, 0.9 + 0.12 * math.log1p(unique_authors))

    triage_scores = [
        float(item["triage_score"])
        for item in signals
        if item.get("triage_score") is not None
    ]
    if triage_scores:
        avg_triage = sum(triage_scores) / len(triage_scores)
        max_triage = max(triage_scores)
        base_score = (avg_triage * 0.6 + max_triage * 0.4) * 1.15 + density_bonus * 0.6
    else:
        # 尚未分诊时的纯互动密度兜底
        base_score = 25.0 + density_bonus

    return round(max(0.0, base_score * author_factor), 2)


def compute_heat_score(
    unique_authors: int,
    total_views: int,
    total_replies: int,
    velocity: float,
) -> float:
    return round(unique_authors * 40.0 + total_views * 0.04 + total_replies * 5.0 + velocity * 2.0, 1)


def compute_priority_score(commercial_score: float, heat_score: float, velocity: float) -> float:
    """L2 综合优先评估排序分：语义商业密度为主，规模热度与动量为辅。"""
    normalized_heat = math.log10(max(10.0, heat_score) + 10.0) * 35.0
    normalized_velocity = min(40.0, math.sqrt(max(0.0, velocity)) * 3.0)
    return round(commercial_score * 1.15 + normalized_heat * 0.45 + normalized_velocity * 0.4, 2)
