import os
import re
import time
from pathlib import Path
from typing import Type, TypeVar, List, Dict, Any

import yaml
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PLUGINS_DIR = PROJECT_ROOT / "plugins"
DEFAULT_DB_PATH = DATA_DIR / "radar.db"
DEFAULT_AUDIT_LOG_PATH = DATA_DIR / "evolution.jsonl"
DEFAULT_SOURCES_PATH = PROJECT_ROOT / "sources.yaml"

load_dotenv(PROJECT_ROOT / ".env")

T = TypeVar("T", bound=BaseModel)


def get_openai_client() -> OpenAI:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key or "your-dashscope" in api_key:
        raise RuntimeError(
            "未检测到有效的 DASHSCOPE_API_KEY，请在项目根目录 .env 中配置后重试。"
        )
    return OpenAI(
        api_key=api_key,
        base_url=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
    )


def get_embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding")


def get_decision_model() -> str:
    return os.getenv("DECISION_MODEL", "qwen3.8-max-0902")


def _normalize_source_entry(raw: Dict[str, Any]) -> Dict[str, Any]:
    """统一信号源生命周期状态：active | quarantined | disabled（兼容旧版 enabled 字段）"""
    entry = dict(raw)
    if "status" not in entry:
        entry["status"] = "active" if entry.get("enabled", True) else "disabled"
    entry.setdefault("id", f"{entry.get('ecosystem', 'src').lower()}_{entry.get('adapter', 'unknown')}")
    entry.setdefault("quarantine_reason", "")
    entry.setdefault("revisit_when", "")
    return entry


def load_sources_config(
    path: Path = DEFAULT_SOURCES_PATH,
    statuses: List[str] | tuple[str, ...] | None = ("active",),
) -> List[Dict[str, Any]]:
    """加载外部信号源配置，默认仅返回 active 源；传入 statuses=None 返回全部源"""
    if not path.exists():
        raw_sources = [
            {"adapter": "discourse", "ecosystem": "n8n", "status": "active", "base_url": "https://community.n8n.io", "pages": 3},
        ]
    else:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        raw_sources = cfg.get("sources", [])

    normalized = [_normalize_source_entry(s) for s in raw_sources]
    if statuses is None:
        return normalized
    allowed = {st.lower() for st in statuses}
    return [s for s in normalized if s["status"].lower() in allowed]


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def call_structured_llm(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema_cls: Type[T],
    temperature: float = 0.1,
    max_retries: int = 3,
    retry_backoff: float = 1.0,
) -> T:
    """带重试与容错剥离的结构化 JSON 调用，防止单条样本格式抖动中断整批评估"""
    last_err: Exception | None = None
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            content = _strip_json_fences(resp.choices[0].message.content or "")
            return schema_cls.model_validate_json(content)
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(retry_backoff * attempt)
    raise RuntimeError(f"LLM 结构化输出失败 (model={model}, schema={schema_cls.__name__}): {last_err}")
