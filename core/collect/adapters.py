from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from core.common.clients import HttpClient, clean_html_to_text
from core.common.schema import SignalEvent, SignalType


@dataclass
class ThreadReply:
    """跨平台统一的回复抽象（Discourse / GitHub / Reddit / 评论区通用）。"""

    author: str
    likes: int
    text: str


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


# ==================== 通用正文与高赞回复编排 / 精选补抓 ====================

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
    return float(signal.views) + float(signal.replies) * 40.0 + float(signal.likes) * 60.0


def enrich_top_signals(
    events: List[SignalEvent],
    detail_fetcher: DetailFn,
    http_client: HttpClient,
    top_n: int = 20,
    max_replies: int = 3,
    skip_ids: Optional[Set[str]] = None,
    preserve_order: bool = False,
) -> int:
    """精选深度补抓调度器：按预算仅对前 top_n 未跳过信号拉取详情并回填正文与高赞回复。"""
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


# ==================== Discourse 适配器与详情补抓 ====================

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


# ==================== GitHub Issues 适配器与评论补抓 ====================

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


# ==================== 小红书主动侦察适配器 (Agent-Reach / OpenCLI) ====================

CommandResult = Tuple[int, str, str]
CommandRunner = Callable[[Sequence[str], int], CommandResult]


def default_command_runner(command: Sequence[str], timeout_sec: int = 75) -> CommandResult:
    """默认子进程执行器，封装外部 CLI 调用并隔离超时与缺失异常。"""
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        return completed.returncode, completed.stdout, completed.stderr
    except FileNotFoundError:
        return 127, "", f"未找到命令: {command[0]}（请先在本地安装 Agent-Reach / OpenCLI）"
    except subprocess.TimeoutExpired:
        return 124, "", f"命令执行超时({timeout_sec}s): {' '.join(command)}"


def parse_chinese_count(raw_value: Any) -> int:
    """将小红书常见中文互动量（如 '1.2万'、'350+'、'1.5k'）解析为整数。"""
    if isinstance(raw_value, bool) or raw_value is None:
        return 0
    if isinstance(raw_value, (int, float)):
        return max(0, int(round(raw_value)))
    text = str(raw_value).strip().lower().replace(",", "").replace("+", "")
    if not text:
        return 0
    multiplier = 1.0
    if text.endswith("万") or text.endswith("w"):
        multiplier, text = 10000.0, text[:-1]
    elif text.endswith("千") or text.endswith("k"):
        multiplier, text = 1000.0, text[:-1]
    match = re.search(r"\d+(?:\.\d+)?", text)
    return max(0, int(round(float(match.group(0)) * multiplier))) if match else 0


def extract_xiaohongshu_note_key(url: str, fallback_id: str = "") -> str:
    """从带 xsec_token 的小红书链接提取稳定 note_id，用于跨检索词去重。"""
    match = re.search(r"/(?:explore|search_result|discovery/item)/([A-Za-z0-9_-]+)", url or "")
    if match:
        return match.group(1)
    return fallback_id.strip() or (url or "").strip()


def run_agent_reach_json(
    args: Sequence[str],
    command_runner: Optional[CommandRunner] = None,
    binary: str = "agent-reach",
    timeout_sec: int = 75,
) -> Tuple[Optional[Any], str]:
    """执行 Agent-Reach 1.6+ 命令并解析单行 JSON 响应信封，返回 (result, error_message)。"""
    runner = command_runner or default_command_runner
    returncode, stdout_text, stderr_text = runner([binary, *args], timeout_sec)
    payload: Optional[Dict[str, Any]] = None
    for line in reversed((stdout_text or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    payload = parsed
                    break
            except json.JSONDecodeError:
                continue

    if payload is None:
        detail = (stderr_text or stdout_text or f"exit={returncode}").strip()[:240]
        return None, detail
    if payload.get("ok") is True:
        return payload.get("result"), ""

    error_obj = payload.get("error") or {}
    code = error_obj.get("code", "UNKNOWN")
    message = error_obj.get("message") or str(error_obj)
    hint = error_obj.get("hint") or ""
    combined = f"[{code}] {message}" + (f" | 建议: {hint}" if hint else "")
    return None, combined.strip()


def _unwrap_agent_reach_items(result: Any) -> List[Dict[str, Any]]:
    if isinstance(result, list):
        return [item for item in result if isinstance(item, dict)]
    if isinstance(result, dict):
        for key in ("items", "notes", "comments", "data", "results"):
            candidate = result.get(key)
            if isinstance(candidate, list):
                return [item for item in candidate if isinstance(item, dict)]
        return [result]
    return []


def _parse_xiaohongshu_replies(raw_comments: Sequence[Dict[str, Any]]) -> List[ThreadReply]:
    replies: List[ThreadReply] = []
    for comment in raw_comments:
        author = str(comment.get("author") or comment.get("nickname") or comment.get("user") or "user")
        likes = parse_chinese_count(comment.get("likes") or comment.get("like_count") or 0)
        text = str(comment.get("content") or comment.get("text") or "").strip()
        if text:
            replies.append(ThreadReply(author=author, likes=likes, text=text))
        nested = comment.get("replies") or comment.get("sub_comments") or []
        if isinstance(nested, list):
            for child in nested:
                if not isinstance(child, dict):
                    continue
                child_text = str(child.get("content") or child.get("text") or "").strip()
                if child_text:
                    replies.append(
                        ThreadReply(
                            author=str(child.get("author") or child.get("nickname") or "user"),
                            likes=parse_chinese_count(child.get("likes") or child.get("like_count") or 0),
                            text=f"[楼中楼] {child_text}",
                        )
                    )
    return replies


def _build_xiaohongshu_event(
    item: Dict[str, Any],
    ecosystem: str,
    layer_label: str,
    query: str,
) -> Optional[SignalEvent]:
    url = str(item.get("url") or item.get("link") or item.get("note_url") or "").strip()
    title = str(item.get("title") or item.get("desc") or "").strip()
    raw_id = str(item.get("note_id") or item.get("id") or "")
    note_key = extract_xiaohongshu_note_key(url, raw_id)
    if not note_key or not title:
        return None

    likes = parse_chinese_count(item.get("likes") or item.get("liked_count") or 0)
    collects = parse_chinese_count(item.get("collects") or item.get("collected_count") or 0)
    comments = parse_chinese_count(item.get("comments") or item.get("comment_count") or 0)
    estimated_views = max(likes * 15 + collects * 25 + comments * 40, 100)
    prefix = f"[侦察层:{layer_label} | 检索词:{query}]" if layer_label else f"[检索词:{query}]"
    snippet = clean_html_to_text(str(item.get("desc") or item.get("content") or ""))
    content = f"{prefix} {snippet}".strip()

    return SignalEvent(
        signal_id=build_signal_id(f"xhs_{ecosystem.lower()}", note_key),
        source="xiaohongshu",
        ecosystem=ecosystem,
        author_hint=str(item.get("author") or item.get("nickname") or item.get("user") or "").strip(),
        title=title[:200],
        content=content,
        url=url,
        views=estimated_views,
        replies=comments,
        likes=likes + collects,
        created_at=str(item.get("created_at") or item.get("time") or ""),
        signal_type=SignalType.RAW.value,
    )


@register_enricher("xiaohongshu")
def fetch_xiaohongshu_detail(
    event: SignalEvent,
    http_client: Optional[HttpClient] = None,
    command_runner: Optional[CommandRunner] = None,
    comments_limit: int = 25,
) -> Tuple[str, List[ThreadReply]]:
    """通过 Agent-Reach 拉取小红书笔记完整正文、标签与前 N 条评论（含楼中楼）。"""
    del http_client
    if not event.url:
        return event.content, []

    read_result, read_error = run_agent_reach_json(
        ["xiaohongshu", "read", event.url],
        command_runner=command_runner,
    )
    body_parts: List[str] = []
    if read_error:
        print(f"  [Enrich:xiaohongshu] 读正文跳过 {event.signal_id}: {read_error}")
    else:
        notes = _unwrap_agent_reach_items(read_result)
        if notes:
            note = notes[0]
            if not event.author_hint and note.get("author"):
                event.author_hint = str(note["author"]).strip()
            desc = str(note.get("desc") or note.get("content") or note.get("body") or "").strip()
            tags = note.get("tags") or []
            tag_text = " ".join(f"#{str(tag).lstrip('#')}" for tag in tags) if isinstance(tags, list) else str(tags)
            if event.content.startswith("[侦察层:") or event.content.startswith("[检索词:"):
                body_parts.append(event.content.split("]", 1)[0] + "]")
            if desc:
                body_parts.append(desc)
            if tag_text.strip():
                body_parts.append(f"标签: {tag_text.strip()}")

    comments_result, comments_error = run_agent_reach_json(
        ["xiaohongshu", "comments", event.url, "--limit", str(max(1, min(50, comments_limit)))],
        command_runner=command_runner,
    )
    replies: List[ThreadReply] = []
    if comments_error:
        print(f"  [Enrich:xiaohongshu] 读评论跳过 {event.signal_id}: {comments_error}")
    else:
        replies = _parse_xiaohongshu_replies(_unwrap_agent_reach_items(comments_result))

    merged_body = "\n".join(part for part in body_parts if part).strip() or event.content
    return merged_body, replies


@register_adapter("xiaohongshu")
def fetch_xiaohongshu_search(
    ecosystem: str,
    queries: Sequence[str],
    layer_label: str = "",
    limit_per_query: int = 8,
    interval_sec: float = 12.0,
    enrich_top_n: int = 0,
    max_replies: int = 8,
    skip_enrich_ids: Optional[Set[str]] = None,
    command_runner: Optional[CommandRunner] = None,
) -> List[SignalEvent]:
    """基于 Agent-Reach 的小红书主动检索适配器（按检索词低频脉冲采样并按 note_id 去重）。"""
    events_by_id: Dict[str, SignalEvent] = {}
    for index, raw_query in enumerate(queries):
        query = str(raw_query).strip()
        if not query:
            continue
        if index > 0 and interval_sec > 0:
            time.sleep(interval_sec)

        result, error_message = run_agent_reach_json(
            ["xiaohongshu", "search", query, "--limit", str(max(1, int(limit_per_query)))],
            command_runner=command_runner,
        )
        if error_message:
            print(f"  [Adapter:xiaohongshu] 检索 '{query}' 失败: {error_message}")
            if "NEED_LOGIN" in error_message or "NEED_SETUP" in error_message:
                break
            continue

        for item in _unwrap_agent_reach_items(result):
            event = _build_xiaohongshu_event(item, ecosystem, layer_label, query)
            if event is None:
                continue
            existing = events_by_id.get(event.signal_id)
            if existing is None or compute_engagement_rank(event) > compute_engagement_rank(existing):
                events_by_id[event.signal_id] = event

    events = list(events_by_id.values())
    if enrich_top_n > 0 and events:
        def detail_fetcher(signal: SignalEvent, client: HttpClient) -> Tuple[str, List[ThreadReply]]:
            return fetch_xiaohongshu_detail(signal, client, command_runner=command_runner)

        enriched = enrich_top_signals(
            events=events,
            detail_fetcher=detail_fetcher,
            http_client=HttpClient(min_interval_sec=0.1),
            top_n=enrich_top_n,
            max_replies=max_replies,
            skip_ids=skip_enrich_ids,
        )
        print(f"  [Adapter:xiaohongshu] {ecosystem}({layer_label or 'custom'}): 列表 {len(events)} 条，深度补抓 {enriched} 条")
    return events


def download_xiaohongshu_media(
    note_url: str,
    output_dir: Path,
    command_runner: Optional[CommandRunner] = None,
    binary: str = "opencli",
) -> Tuple[bool, str]:
    """按需调用 OpenCLI 下载小红书笔记截图/视频到本地目录，供视觉模型或人工复核。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    runner = command_runner or default_command_runner
    returncode, stdout_text, stderr_text = runner(
        [binary, "xiaohongshu", "download", note_url, "--output", str(output_dir)],
        120,
    )
    if returncode == 0:
        return True, (stdout_text or f"媒体已下载至 {output_dir}").strip()
    return False, (stderr_text or stdout_text or f"下载失败(exit={returncode})").strip()
