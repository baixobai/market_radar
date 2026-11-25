from __future__ import annotations

import html
import re
import time
from typing import Dict, Optional
from urllib.parse import urlparse

import requests

DEFAULT_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) MarketRadarFramework/2.2"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class HttpClient:
    """共享 HTTP 客户端：按域名节流、连接池复用与 429/5xx 指数退避重试。"""

    def __init__(
        self,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 15.0,
        min_interval_sec: float = 0.35,
        max_retries: int = 3,
        backoff_sec: float = 1.0,
        default_headers: Optional[Dict[str, str]] = None,
    ) -> None:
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

    def _throttle(self, url: str) -> None:
        host = urlparse(url).netloc
        now = time.monotonic()
        last_ts = self._last_host_ts.get(host, 0.0)
        wait_sec = self.min_interval_sec - (now - last_ts)
        if wait_sec > 0:
            time.sleep(wait_sec)
        self._last_host_ts[host] = time.monotonic()

    def get_json(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, object]] = None,
    ) -> Optional[object]:
        """带礼貌限速与退避重试的 JSON 拉取；失败返回 None 不中断批处理。"""
        for attempt in range(1, self.max_retries + 1):
            self._throttle(url)
            try:
                response = self.session.get(
                    url,
                    headers=headers,
                    params=params,
                    timeout=self.timeout,
                )
                if response.status_code == 200:
                    return response.json()
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = response.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else self.backoff_sec * attempt
                    )
                    time.sleep(min(delay, 10.0))
                    continue
                return None
            except requests.RequestException:
                if attempt < self.max_retries:
                    time.sleep(self.backoff_sec * attempt)
                    continue
                return None
        return None


def clean_html_to_text(raw_text: str) -> str:
    """零依赖 HTML / 脚本标签清洗，保留可读文本供向量化与评估使用。"""
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"</?(p|br|div|li|blockquote|h[1-6]|tr)[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()
