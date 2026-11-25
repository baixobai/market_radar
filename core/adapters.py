import hashlib
import os
from typing import Callable, Dict, List, Optional, Set, Tuple

from core.fetch_utils import (
    HttpClient,
    ThreadReply,
    clean_html_to_text,
    enrich_top_signals,
)
from core.schema import SignalEvent

ADAPTER_REGISTRY: Dict[str, Callable[..., List[SignalEvent]]] = {}


def register_adapter(name: str):
    def decorator(fn: Callable[..., List[SignalEvent]]):
        ADAPTER_REGISTRY[name] = fn
        return fn
    return decorator


def make_id(prefix: str, raw_key: str) -> str:
    return f"{prefix}_{hashlib.sha256(raw_key.encode('utf-8')).hexdigest()[:16]}"


# ==============================================================================
# Discourse 适配器（两阶段：宽拉列表 + Top N 补抓主帖正文与高赞回复）
# ==============================================================================

def _extract_discourse_post_likes(post: Dict) -> int:
    for act in post.get("actions_summary") or []:
        # Discourse action_type id=2 为 Like
        if act.get("id") == 2:
            return int(act.get("count", 0) or 0)
    return int(round(float(post.get("score", 0) or 0)))


def _discourse_detail_fetcher(base_url: str, topic_id_map: Dict[str, str]):
    base = base_url.rstrip("/")

    def _fetch(ev: SignalEvent, client: HttpClient) -> Tuple[str, List[ThreadReply]]:
        tid = topic_id_map.get(ev.signal_id)
        if not tid:
            return ev.content, []
        data = client.get_json(f"{base}/t/{tid}.json")
        if not isinstance(data, dict):
            return ev.content, []

        posts = data.get("post_stream", {}).get("posts", [])
        if not posts:
            return ev.content, []

        op = posts[0]
        body = op.get("cooked") or op.get("raw") or ev.content
        if not ev.author_hint and op.get("username"):
            ev.author_hint = op.get("username", "")

        replies: List[ThreadReply] = []
        for p in posts[1:]:
            cooked = p.get("cooked") or ""
            if not cooked:
                continue
            replies.append(
                ThreadReply(
                    author=p.get("username") or "user",
                    likes=_extract_discourse_post_likes(p),
                    text=cooked,
                )
            )
        return body, replies

    return _fetch


@register_adapter("discourse")
def fetch_discourse(
    ecosystem: str,
    base_url: str,
    pages: int = 3,
    enrich_top_n: int = 20,
    max_replies: int = 3,
    skip_enrich_ids: Optional[Set[str]] = None,
    http_client: Optional[HttpClient] = None,
) -> List[SignalEvent]:
    """L1 Discourse 社区适配器：无关键词偏见拉取 Top + Latest，并按预算对高互动帖补抓正文与高赞回复"""
    client = http_client or HttpClient(min_interval_sec=0.35)
    base = base_url.rstrip("/")
    events: Dict[str, SignalEvent] = {}
    topic_id_map: Dict[str, str] = {}
    endpoints = ["/top.json?period=monthly", "/latest.json"]

    for ep in endpoints:
        for page in range(pages):
            sep = "&" if "?" in ep else "?"
            url = f"{base}{ep}{sep}page={page}"
            data = client.get_json(url)
            if not isinstance(data, dict):
                break
            user_map = {
                u.get("id"): u.get("username", "")
                for u in (data.get("users") or [])
                if u.get("id") is not None
            }
            topics = data.get("topic_list", {}).get("topics", [])
            if not topics:
                break
            for t in topics:
                if t.get("pinned"):
                    continue
                tid = str(t["id"])
                sid = make_id(f"disc_{ecosystem.lower()}", tid)
                topic_id_map[sid] = tid
                posters = t.get("posters") or []
                op_username = user_map.get(posters[0].get("user_id"), "") if posters else ""
                events[sid] = SignalEvent(
                    signal_id=sid,
                    source="discourse",
                    ecosystem=ecosystem,
                    author_hint=op_username,
                    title=t.get("title", ""),
                    content=clean_html_to_text(t.get("excerpt") or ""),
                    url=f"{base}/t/{t.get('slug')}/{tid}",
                    views=t.get("views", 0),
                    replies=t.get("posts_count", 0),
                    likes=t.get("like_count", 0),
                    created_at=t.get("created_at", ""),
                    signal_type="PAIN",
                )

    event_list = list(events.values())
    enriched = enrich_top_signals(
        events=event_list,
        detail_fetcher=_discourse_detail_fetcher(base, topic_id_map),
        http_client=client,
        top_n=enrich_top_n,
        max_replies=max_replies,
        skip_ids=skip_enrich_ids,
    )
    if enrich_top_n > 0:
        print(f"  [Adapter:discourse] {ecosystem}: 列表 {len(event_list)} 条，深度补抓正文+高赞回复 {enriched} 条")
    return event_list


# ==============================================================================
# GitHub Issues 适配器（两阶段：按高评论拉取 + Top N 补抓高赞评论）
# ==============================================================================

def _github_headers() -> Dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _github_detail_fetcher(repo: str, issue_num_map: Dict[str, str], headers: Dict[str, str]):
    def _fetch(ev: SignalEvent, client: HttpClient) -> Tuple[str, List[ThreadReply]]:
        num = issue_num_map.get(ev.signal_id)
        if not num:
            return ev.content, []
        url = f"https://api.github.com/repos/{repo}/issues/{num}/comments"
        comments = client.get_json(url, headers=headers, params={"per_page": 30})
        if not isinstance(comments, list):
            return ev.content, []

        replies: List[ThreadReply] = []
        for c in comments:
            user = (c.get("user") or {}).get("login", "user")
            # 跳过常见 bot 自动留言，提高商业信号纯度
            if user.endswith("[bot]") or "bot" in user.lower():
                continue
            body = c.get("body") or ""
            if not body:
                continue
            likes = int((c.get("reactions") or {}).get("total_count", 0) or 0)
            replies.append(ThreadReply(author=user, likes=likes, text=body))
        return ev.content, replies

    return _fetch


@register_adapter("github_issues")
def fetch_github_issues(
    ecosystem: str,
    repo: str,
    per_page: int = 50,
    enrich_top_n: int = 20,
    max_replies: int = 3,
    skip_enrich_ids: Optional[Set[str]] = None,
    http_client: Optional[HttpClient] = None,
) -> List[SignalEvent]:
    """L1 GitHub 高互动 Issues 适配器：按评论数倒序拉取，并对 Top N 补抓高赞评论"""
    headers = _github_headers()
    # 无 GITHUB_TOKEN 时 GitHub 匿名限额为 60 req/h，自动保守控制间隔与上限
    has_token = "Authorization" in headers
    client = http_client or HttpClient(min_interval_sec=0.3 if has_token else 0.8)
    effective_top_n = enrich_top_n if has_token else min(enrich_top_n, 15)

    # 使用 GitHub Search API 严格限定 is:issue，避免 /repos/{repo}/issues 混入大量 PR 导致结果几乎为空
    url = "https://api.github.com/search/issues"
    data = client.get_json(
        url,
        headers=headers,
        params={
            "q": f"repo:{repo} is:issue is:open",
            "sort": "comments",
            "order": "desc",
            "per_page": min(per_page, 100),
        },
    )
    items = data.get("items", []) if isinstance(data, dict) else (data if isinstance(data, list) else None)
    if not isinstance(items, list):
        print(f"  [Adapter:github_issues] {repo}: 未获取到数据（可检查网络或在 .env 配置 GITHUB_TOKEN 提升限额）")
        return []

    events: List[SignalEvent] = []
    issue_num_map: Dict[str, str] = {}
    for item in items:
        if "pull_request" in item:
            continue
        num = str(item["number"])
        sid = make_id(f"gh_{ecosystem.lower()}", f"{repo}#{num}")
        issue_num_map[sid] = num
        events.append(
            SignalEvent(
                signal_id=sid,
                source="github_issues",
                ecosystem=ecosystem,
                author_hint=(item.get("user") or {}).get("login", ""),
                title=item.get("title", ""),
                content=clean_html_to_text((item.get("body") or "")[:1200]),
                url=item.get("html_url", ""),
                views=int(item.get("comments", 0)) * 50,
                replies=int(item.get("comments", 0)),
                likes=int((item.get("reactions") or {}).get("total_count", 0)),
                created_at=item.get("created_at", ""),
                signal_type="PAIN",
            )
        )

    enriched = enrich_top_signals(
        events=events,
        detail_fetcher=_github_detail_fetcher(repo, issue_num_map, headers),
        http_client=client,
        top_n=effective_top_n,
        max_replies=max_replies,
        skip_ids=skip_enrich_ids,
    )
    if effective_top_n > 0:
        token_note = "" if has_token else "（无 GITHUB_TOKEN，已自动限流保护）"
        print(f"  [Adapter:github_issues] {repo}: 列表 {len(events)} 条，深度补抓高赞评论 {enriched} 条{token_note}")
    return events


# ==============================================================================
# 手动赚钱标杆适配器
# ==============================================================================

@register_adapter("manual_benchmark")
def create_manual_benchmark(ecosystem: str, title: str, content: str, url: str = "") -> List[SignalEvent]:
    """L1 正向赚钱标杆手动投喂适配器"""
    sid = make_id("bench", f"{ecosystem}:{title}:{url}")
    return [
        SignalEvent(
            signal_id=sid,
            source="manual_benchmark",
            ecosystem=ecosystem,
            title=title,
            content=content,
            url=url,
            views=10000,
            replies=50,
            likes=100,
            signal_type="BENCHMARK",
        )
    ]
