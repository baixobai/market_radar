"""
L1 信号接入公共基础设施（与具体平台解耦）：
- HttpClient：统一连接池、限速、重试退避与可选 Token 注入
- clean_html_to_text：零依赖 HTML 清洗
- ThreadReply & format_enriched_content：统一的正文 + 高赞回复格式化契约
- enrich_top_signals：通用的两阶段“宽拉列表 -> 精选 Top N 深度补抓”管线
"""
from __future__ import annotations

import html
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

import requests

from core.schema import SignalEvent

DEFAULT_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) MarketRadarFramework/2.1"


@dataclass
class ThreadReply:
    """跨平台统一的回复抽象（Discourse / GitHub / Reddit / 评论区通用）"""
    author: str
    likes: int
    text: str


class HttpClient:
    """低耦合共享 HTTP 客户端：按域名节流、自动重试 429/5xx、复用 TCP 连接"""

    def __init__(
        self,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 15.0,
        min_interval_sec: float = 0.35,
        max_retries: int = 3,
        backoff_sec: float = 1.0,
        default_headers: Optional[Dict[str, str]] = None,
    ):
        self.session = requests.Session()
        self.timeout = timeout
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self.backoff_sec = backoff_sec
        self._last_host_ts: Dict[str, float] = {}

        headers = {"User-Agent": user_agent}
        if default_headers:
            headers.update(default_headers)
        self.session.headers.update(headers)

    def _throttle(self, url: str):
        host = urlparse(url).netloc
        now = time.monotonic()
        last = self._last_host_ts.get(host, 0.0)
        wait = self.min_interval_sec - (now - last)
        if wait > 0:
            time.sleep(wait)
        self._last_host_ts[host] = time.monotonic()

    def get_json(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, object]] = None,
    ) -> Optional[object]:
        """带礼貌限速与重试退避的 JSON 拉取；失败时返回 None 而不中断批处理"""
        for attempt in range(1, self.max_retries + 1):
            self._throttle(url)
            try:
                resp = self.session.get(
                    url,
                    headers=headers,
                    params=params,
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff_sec * attempt
                    time.sleep(min(delay, 10.0))
                    continue
                return None
            except requests.RequestException:
                if attempt < self.max_retries:
                    time.sleep(self.backoff_sec * attempt)
                    continue
                return None
        return None


def clean_html_to_text(raw: str) -> str:
    """零依赖 HTML / Markdown 噪声清洗，保留可读文本用于向量化与商业评估"""
    if not raw:
        return ""
    text = html.unescape(raw)
    # 剥离 script/style 块与冗余引用图片标签
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    # 块级换行转空格/分句，防止词粘连
    text = re.sub(r"</?(p|br|div|li|blockquote|h[1-6]|tr)[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    # 折叠连续空白
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def format_enriched_content(
    body: str,
    replies: Sequence[ThreadReply],
    max_replies: int = 3,
    max_body_chars: int = 900,
    max_reply_chars: int = 320,
    max_total_chars: int = 2000,
) -> str:
    """将任意平台的【正文 + 回复列表】统一编排为高信息密度文本（按赞数排序）"""
    parts: List[str] = []
    cleaned_body = clean_html_to_text(body)
    if cleaned_body:
        parts.append(f"[主帖正文] {cleaned_body[:max_body_chars]}")

    valid_replies = [
        ThreadReply(
            author=(r.author or "user").strip(),
            likes=max(0, int(r.likes or 0)),
            text=clean_html_to_text(r.text),
        )
        for r in replies
    ]
    valid_replies = [r for r in valid_replies if len(r.text) >= 12]
    # 优先高赞回复，同赞按信息量（长度）排序
    valid_replies.sort(key=lambda r: (r.likes, len(r.text)), reverse=True)

    top_replies = valid_replies[:max_replies]
    if top_replies:
        reply_lines = []
        for idx, r in enumerate(top_replies, 1):
            snippet = r.text[:max_reply_chars].replace("\n", " ")
            reply_lines.append(f"({idx}) [赞:{r.likes}|@{r.author}] {snippet}")
        parts.append("[高赞回复] " + " || ".join(reply_lines))

    combined = "\n".join(parts).strip()
    return combined[:max_total_chars]


def compute_engagement_rank(ev: SignalEvent) -> float:
    """跨平台通用的互动含金量排序指标，用于筛选值得深度抓取的 Top N 信号"""
    return float(ev.views) + float(ev.replies) * 40.0 + float(ev.likes) * 60.0


DetailFetcher = Callable[[SignalEvent, HttpClient], Tuple[str, List[ThreadReply]]]


def enrich_top_signals(
    events: List[SignalEvent],
    detail_fetcher: DetailFetcher,
    http_client: HttpClient,
    top_n: int = 20,
    max_replies: int = 3,
    skip_ids: Optional[Set[str]] = None,
) -> int:
    """
    通用两阶段深度补抓调度器：
    仅对互动排序前 top_n 且未跳过（如已抓过深度内容）的信号调用平台专属 detail_fetcher，
    再用统一的 format_enriched_content 回填 event.content。返回成功补抓条数。
    """
    if top_n <= 0 or not events:
        return 0

    skip = skip_ids or set()
    candidates = [ev for ev in events if ev.signal_id not in skip]
    candidates.sort(key=compute_engagement_rank, reverse=True)

    enriched_count = 0
    for ev in candidates[:top_n]:
        try:
            body, replies = detail_fetcher(ev, http_client)
            formatted = format_enriched_content(
                body=body or ev.content,
                replies=replies,
                max_replies=max_replies,
            )
            if formatted and len(formatted) > len(ev.content):
                ev.content = formatted
                enriched_count += 1
        except Exception as e:
            print(f"[Enrich] 跳过异常 {ev.signal_id}: {e}")
    return enriched_count
