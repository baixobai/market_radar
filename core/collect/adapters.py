from __future__ import annotations

import hashlib
import os
import re
from typing import Callable, Dict, List, Optional, Set, Tuple

from core.collect.enricher import ThreadReply, enrich_top_signals
from core.common.http import HttpClient, clean_html_to_text
from core.common.schema import SignalEvent, SignalType

AdapterFn = Callable[..., List[SignalEvent]]
DetailFn = Callable[[SignalEvent, HttpClient], Tuple[str, List[ThreadReply]]]

ADAPTER_REGISTRY: Dict[str, AdapterFn] = {}
ENRICHER_REGISTRY: Dict[str, DetailFn] = {}


def register_adapter(name: str) -> Callable[[AdapterFn], AdapterFn]:
    def decorator(func: AdapterFn) -> AdapterFn:
        ADAPTER_REGISTRY[name] = func
        return func
    return decorator


def register_enricher(name: str) -> Callable[[DetailFn], DetailFn]:
    def decorator(func: DetailFn) -> DetailFn:
        ENRICHER_REGISTRY[name] = func
        return func
    return decorator


def build_signal_id(prefix: str, raw_key: str) -> str:
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


# ==================== Discourse 适配器与精准详情补抓 ====================

def extract_discourse_likes(post: Dict[str, object]) -> int:
    actions = post.get("actions_summary")
    if isinstance(actions, list):
        for action in actions:
            if isinstance(action, dict) and action.get("id") == 2:
                return int(action.get("count", 0) or 0)
    return int(round(float(post.get("score", 0) or 0)))


@register_enricher("discourse")
def fetch_discourse_detail(event: SignalEvent, http_client: HttpClient) -> Tuple[str, List[ThreadReply]]:
    match = re.match(r"^(https?://[^/]+)/t/[^/]+/(\d+)", event.url or "")
    if not match:
        return event.content, []
    base_url, topic_id = match.group(1), match.group(2)
    payload = http_client.get_json(f"{base_url}/t/{topic_id}.json")
    if not isinstance(payload, dict):
        return event.content, []

    posts = (payload.get("post_stream") or {}).get("posts", [])
    if not posts:
        return event.content, []

    opening_post = posts[0]
    body = opening_post.get("cooked") or opening_post.get("raw") or event.content
    if not event.author_hint and opening_post.get("username"):
        event.author_hint = str(opening_post["username"])

    replies: List[ThreadReply] = []
    for post in posts[1:]:
        cooked = post.get("cooked") or ""
        if cooked:
            replies.append(
                ThreadReply(
                    author=str(post.get("username") or "user"),
                    likes=extract_discourse_likes(post),
                    text=str(cooked),
                )
            )
    return str(body), replies


@register_adapter("discourse")
def fetch_discourse(
    ecosystem: str,
    base_url: str,
    pages: int = 3,
    enrich_top_n: int = 0,
    max_replies: int = 3,
    skip_enrich_ids: Optional[Set[str]] = None,
    http_client: Optional[HttpClient] = None,
) -> List[SignalEvent]:
    """拉取 Discourse Top 月榜 + Latest 讨论（默认浅层快抓，支持按需补抓详情）。"""
    client = http_client or HttpClient(min_interval_sec=0.35)
    normalized_base = base_url.rstrip("/")
    events_by_id: Dict[str, SignalEvent] = {}

    for endpoint in ("/top.json?period=monthly", "/latest.json"):
        for page in range(pages):
            separator = "&" if "?" in endpoint else "?"
            payload = client.get_json(f"{normalized_base}{endpoint}{separator}page={page}")
            if not isinstance(payload, dict):
                break
            user_map = {
                user.get("id"): user.get("username", "")
                for user in (payload.get("users") or [])
                if user.get("id") is not None
            }
            topics = (payload.get("topic_list") or {}).get("topics", [])
            if not topics:
                break
            for topic in topics:
                if topic.get("pinned"):
                    continue
                topic_id = str(topic["id"])
                signal_id = build_signal_id(f"disc_{ecosystem.lower()}", topic_id)
                posters = topic.get("posters") or []
                op_username = user_map.get(posters[0].get("user_id"), "") if posters else ""
                events_by_id[signal_id] = SignalEvent(
                    signal_id=signal_id,
                    source="discourse",
                    ecosystem=ecosystem,
                    author_hint=str(op_username or ""),
                    title=str(topic.get("title", "")),
                    content=clean_html_to_text(str(topic.get("excerpt") or "")),
                    url=f"{normalized_base}/t/{topic.get('slug')}/{topic_id}",
                    views=int(topic.get("views", 0)),
                    replies=int(topic.get("posts_count", 0)),
                    likes=int(topic.get("like_count", 0)),
                    created_at=str(topic.get("created_at", "")),
                    signal_type=SignalType.RAW.value,
                )

    events = list(events_by_id.values())
    if enrich_top_n > 0:
        enriched = enrich_top_signals(
            events=events,
            detail_fetcher=fetch_discourse_detail,
            http_client=client,
            top_n=enrich_top_n,
            max_replies=max_replies,
            skip_ids=skip_enrich_ids,
        )
        print(f"  [Adapter:discourse] {ecosystem}: 列表 {len(events)} 条，深度补抓 {enriched} 条")
    return events


# ==================== GitHub Issues 适配器与精准评论补抓 ====================

def build_github_headers() -> Dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


@register_enricher("github_issues")
def fetch_github_issue_detail(event: SignalEvent, http_client: HttpClient) -> Tuple[str, List[ThreadReply]]:
    match = re.match(r"^https?://github\.com/([^/]+/[^/]+)/issues/(\d+)", event.url or "")
    if not match:
        return event.content, []
    repo, issue_number = match.group(1), match.group(2)
    comments = http_client.get_json(
        f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments",
        headers=build_github_headers(),
        params={"per_page": 30},
    )
    if not isinstance(comments, list):
        return event.content, []

    replies: List[ThreadReply] = []
    for comment in comments:
        author = str((comment.get("user") or {}).get("login", "user"))
        if author.endswith("[bot]") or "bot" in author.lower():
            continue
        body = comment.get("body") or ""
        if body:
            likes = int((comment.get("reactions") or {}).get("total_count", 0) or 0)
            replies.append(ThreadReply(author=author, likes=likes, text=str(body)))
    return event.content, replies


@register_adapter("github_issues")
def fetch_github_issues(
    ecosystem: str,
    repo: str,
    per_page: int = 50,
    enrich_top_n: int = 0,
    max_replies: int = 3,
    query_extra: str = "",
    skip_enrich_ids: Optional[Set[str]] = None,
    http_client: Optional[HttpClient] = None,
) -> List[SignalEvent]:
    """通过 GitHub Search API 严格拉取 Open Issues（支持 query_extra 过滤纯 bug 标签）。"""
    headers = build_github_headers()
    has_token = "Authorization" in headers
    client = http_client or HttpClient(min_interval_sec=0.3 if has_token else 0.8)

    query = f"repo:{repo} is:issue is:open"
    if query_extra.strip():
        query = f"{query} {query_extra.strip()}"

    payload = client.get_json(
        "https://api.github.com/search/issues",
        headers=headers,
        params={"q": query, "sort": "comments", "order": "desc", "per_page": min(per_page, 100)},
    )
    items = payload.get("items", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else None)
    if not isinstance(items, list):
        print(f"  [Adapter:github_issues] {repo}: 未获取到数据（可检查网络或配置 GITHUB_TOKEN）")
        return []

    events: List[SignalEvent] = []
    for item in items:
        if "pull_request" in item:
            continue
        issue_number = str(item["number"])
        signal_id = build_signal_id(f"gh_{ecosystem.lower()}", f"{repo}#{issue_number}")
        comments_count = int(item.get("comments", 0))
        events.append(
            SignalEvent(
                signal_id=signal_id,
                source="github_issues",
                ecosystem=ecosystem,
                author_hint=str((item.get("user") or {}).get("login", "")),
                title=str(item.get("title", "")),
                content=clean_html_to_text(str(item.get("body") or "")[:1200]),
                url=str(item.get("html_url", "")),
                views=comments_count * 50,
                replies=comments_count,
                likes=int((item.get("reactions") or {}).get("total_count", 0)),
                created_at=str(item.get("created_at", "")),
                signal_type=SignalType.RAW.value,
            )
        )

    effective_top_n = enrich_top_n if has_token else min(enrich_top_n, 15)
    if effective_top_n > 0:
        enriched = enrich_top_signals(
            events=events,
            detail_fetcher=fetch_github_issue_detail,
            http_client=client,
            top_n=effective_top_n,
            max_replies=max_replies,
            skip_ids=skip_enrich_ids,
        )
        print(f"  [Adapter:github_issues] {repo}: 列表 {len(events)} 条，深度补抓 {enriched} 条")
    return events


@register_adapter("manual_benchmark")
def create_manual_benchmark(ecosystem: str, title: str, content: str, url: str = "") -> List[SignalEvent]:
    """正向赚钱标杆手动投喂适配器。"""
    signal_id = build_signal_id("bench", f"{ecosystem}:{title}:{url}")
    return [
        SignalEvent(
            signal_id=signal_id,
            source="manual_benchmark",
            ecosystem=ecosystem,
            title=title,
            content=content,
            url=url,
            views=10000,
            replies=50,
            likes=100,
            signal_type=SignalType.BENCHMARK.value,
        )
    ]
