from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import requests

from core.common.http import RETRYABLE_STATUS_CODES
from core.common.schema import SignalType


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
        self.session.headers.update({
            "Authorization": api_key,
            "Content-Type": "application/json",
        })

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
                "signal_type": {
                    "type": "choice",
                    "choice": choice,
                    "confidence": confidence,
                    "probabilities": {choice: confidence},
                },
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
