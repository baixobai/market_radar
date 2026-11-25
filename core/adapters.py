import hashlib
import time
from typing import List, Dict, Any, Callable
import requests
from core.schema import SignalEvent

ADAPTER_REGISTRY: Dict[str, Callable[..., List[SignalEvent]]] = {}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) MarketRadarFramework/2.0"
}


def register_adapter(name: str):
    def decorator(fn: Callable[..., List[SignalEvent]]):
        ADAPTER_REGISTRY[name] = fn
        return fn
    return decorator


def make_id(prefix: str, raw_key: str) -> str:
    return f"{prefix}_{hashlib.sha256(raw_key.encode('utf-8')).hexdigest()[:16]}"


@register_adapter("discourse")
def fetch_discourse(ecosystem: str, base_url: str, pages: int = 3) -> List[SignalEvent]:
    """L1 Discourse 社区适配器：无关键词偏见全量拉取 Top + Latest"""
    events: Dict[str, SignalEvent] = {}
    endpoints = ["/top.json?period=monthly", "/latest.json"]

    for ep in endpoints:
        for page in range(pages):
            sep = "&" if "?" in ep else "?"
            url = f"{base_url.rstrip('/')}{ep}{sep}page={page}"
            try:
                resp = requests.get(url, headers=HEADERS, timeout=15)
                if resp.status_code != 200:
                    break
                topics = resp.json().get("topic_list", {}).get("topics", [])
                if not topics:
                    break
                for t in topics:
                    if t.get("pinned"):
                        continue
                    tid = str(t["id"])
                    sid = make_id(f"disc_{ecosystem.lower()}", tid)
                    events[sid] = SignalEvent(
                        signal_id=sid,
                        source="discourse",
                        ecosystem=ecosystem,
                        title=t.get("title", ""),
                        content=(t.get("excerpt") or "").replace("\n", " "),
                        url=f"{base_url.rstrip('/')}/t/{t.get('slug')}/{tid}",
                        views=t.get("views", 0),
                        replies=t.get("posts_count", 0),
                        likes=t.get("like_count", 0),
                        created_at=t.get("created_at", ""),
                        signal_type="PAIN"
                    )
            except Exception as e:
                print(f"[Adapter:discourse] 采集异常 {url}: {e}")
            time.sleep(0.35)

    return list(events.values())


@register_adapter("github_issues")
def fetch_github_issues(ecosystem: str, repo: str, per_page: int = 50) -> List[SignalEvent]:
    """L1 GitHub 高互动 Issues 适配器（按评论数排序）"""
    url = f"https://api.github.com/repos/{repo}/issues?state=open&sort=comments&direction=desc&per_page={per_page}"
    events: List[SignalEvent] = []
    try:
        resp = requests.get(url, headers={"Accept": "application/vnd.github+json", **HEADERS}, timeout=15)
        if resp.status_code == 200:
            for item in resp.json():
                if "pull_request" in item:
                    continue
                num = str(item["number"])
                sid = make_id(f"gh_{ecosystem.lower()}", num)
                events.append(SignalEvent(
                    signal_id=sid,
                    source="github_issues",
                    ecosystem=ecosystem,
                    author_hint=item.get("user", {}).get("login", ""),
                    title=item.get("title", ""),
                    content=(item.get("body") or "")[:1200].replace("\n", " "),
                    url=item.get("html_url", ""),
                    views=item.get("comments", 0) * 50,
                    replies=item.get("comments", 0),
                    likes=item.get("reactions", {}).get("total_count", 0),
                    created_at=item.get("created_at", ""),
                    signal_type="PAIN"
                ))
    except Exception as e:
        print(f"[Adapter:github_issues] 采集异常 {repo}: {e}")
    return events


@register_adapter("manual_benchmark")
def create_manual_benchmark(ecosystem: str, title: str, content: str, url: str = "") -> List[SignalEvent]:
    """L1 正向赚钱标杆手动投喂适配器"""
    sid = make_id("bench", f"{ecosystem}:{title}:{url}")
    return [SignalEvent(
        signal_id=sid,
        source="manual_benchmark",
        ecosystem=ecosystem,
        title=title,
        content=content,
        url=url,
        views=10000,
        replies=50,
        likes=100,
        signal_type="BENCHMARK"
    )]
