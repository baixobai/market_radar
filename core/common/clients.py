from __future__ import annotations

import html
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type, TypeVar
from urllib.parse import urlparse

import requests
from openai import OpenAI
from pydantic import BaseModel

from core.common.schema import SignalType

DEFAULT_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) MarketRadarFramework/2.2"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

SchemaType = TypeVar("SchemaType", bound=BaseModel)


# ==================== 共享 HTTP 客户端与 HTML 清洗 ====================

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
        wait_sec = self.min_interval_sec - (now - self._last_host_ts.get(host, 0.0))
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
                response = self.session.get(url, headers=headers, params=params, timeout=self.timeout)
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


# ==================== 生成式 LLM 结构化调用封装 ====================

def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def call_structured_llm(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema_cls: Type[SchemaType],
    temperature: float = 0.1,
    max_retries: int = 3,
    retry_backoff: float = 1.0,
) -> SchemaType:
    """带重试与代码块剥离的结构化 JSON 调用，防止单条抖动中断整批评估。"""
    last_error: Optional[Exception] = None
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    for attempt in range(1, max_retries + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            content = _strip_json_fences(completion.choices[0].message.content or "")
            return schema_cls.model_validate_json(content)
        except Exception as error:
            last_error = error
            if attempt < max_retries:
                time.sleep(retry_backoff * attempt)
    raise RuntimeError(f"LLM 结构化输出失败 (model={model}, schema={schema_cls.__name__}): {last_error}")


# ==================== 决策模型（System One）协议客户端 ====================

class DecisionBackend(ABC):
    """决策模型抽象协议，与具体业务问题解耦，支持线上 System One 与离线测试替身。"""

    @abstractmethod
    def decide(self, state: Dict[str, Any], questions: Dict[str, Any]) -> Dict[str, Any]:
        """对结构化 state 并行评估多道 choice/noul/score 判定题，返回标准化响应字典。"""
        raise NotImplementedError


class SystemOneClient(DecisionBackend):
    """阿里云百炼 Decision Model (System One 协议) 客户端：零输出 Token、毫秒级概率判定。"""

    def __init__(
        self,
        api_key: str,
        endpoint_url: str,
        model: str = "decision-model-preview",
        timeout: float = 20.0,
        max_retries: int = 4,
        retry_backoff: float = 1.5,
    ) -> None:
        if not api_key or "your-dashscope" in api_key:
            raise RuntimeError("未检测到有效的 DASHSCOPE_API_KEY，无法调用 System One 决策模型。")
        self.endpoint_url = endpoint_url
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.session = requests.Session()
        self.session.headers.update({"Authorization": api_key, "Content-Type": "application/json"})

    def decide(self, state: Dict[str, Any], questions: Dict[str, Any]) -> Dict[str, Any]:
        payload = {"model": self.model, "state": state, "questions": questions}
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.post(self.endpoint_url, json=payload, timeout=self.timeout)
                if response.status_code == 200:
                    body = response.json()
                    return {
                        "answers": body.get("answers", {}),
                        "latency_ms": float(body.get("latency_ms", 0.0)),
                        "usage": body.get("usage", {}),
                        "request_id": body.get("request_id", ""),
                    }
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(self.retry_backoff * attempt)
                    continue
                raise RuntimeError(f"SystemOne HTTP {response.status_code}: {response.text[:300]}")
            except Exception as error:
                last_error = error
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * attempt)
                    continue
        raise RuntimeError(f"SystemOne 决策请求失败: {last_error}")


class HeuristicDecisionBackend(DecisionBackend):
    """离线确定性兜底后端（用于单元测试与无外网环境的流程验证）。"""

    def decide(self, state: Dict[str, Any], questions: Dict[str, Any]) -> Dict[str, Any]:
        text = f"{state.get('title', '')} {state.get('content', '')}".lower()

        if re.search(r"\[hiring\]|looking to hire|contractor|i can pay", text):
            choice, confidence, tier = SignalType.BUDGET_DEMAND.value, 0.90, 2.0
            bleeding_prob, bug_prob, pay_prob, debate_prob = 0.30, 0.05, 0.95, 0.05
        elif re.search(r"i built|early access|disclosure first|would you pay \$\d+", text):
            choice, confidence, tier = SignalType.COMPETITOR_BENCHMARK.value, 0.85, 2.5
            bleeding_prob, bug_prob, pay_prob, debate_prob = 0.50, 0.05, 0.85, 0.10
        elif re.search(r"product designer at|after update|connection rejected|regression|crash|oom|typeerror", text):
            choice, confidence, tier = SignalType.VENDOR_SIGNAL.value, 0.90, 0.4
            bleeding_prob, bug_prob, pay_prob, debate_prob = 0.20, 0.92, 0.05, 0.05
        elif re.search(r"imagine |would you let |my training|beginner", text):
            choice, confidence, tier = SignalType.NOISE.value, 0.85, 0.3
            bleeding_prob, bug_prob, pay_prob, debate_prob = 0.15, 0.05, 0.10, 0.88
        else:
            choice, confidence, tier = SignalType.PAIN.value, 0.82, 2.1
            bleeding_prob, bug_prob, debate_prob = 0.82, 0.10, 0.10
            pay_prob = 0.60 if re.search(r"agency|client|retainer|\$\d+", text) else 0.25

        return {
            "answers": {
                "signal_type": {"type": "choice", "choice": choice, "confidence": confidence, "probabilities": {choice: confidence}},
                "is_first_person_bleeding": {"type": "noul", "noul": bleeding_prob},
                "is_vendor_bug": {"type": "noul", "noul": bug_prob},
                "is_hypothetical_debate": {"type": "noul", "noul": debate_prob},
                "has_payment_signal": {"type": "noul", "noul": pay_prob},
                "commercial_tier": {"type": "score", "score": tier, "confidence": 0.82},
            },
            "latency_ms": 0.5,
            "usage": {"input_tokens": 0},
            "request_id": "heuristic-local",
        }
