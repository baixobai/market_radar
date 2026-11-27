from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml
from dotenv import load_dotenv
from openai import OpenAI

from core.common.schema import SourceStatus

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
PLUGINS_DIR = PROJECT_ROOT / "plugins"

DEFAULT_DB_PATH = DATA_DIR / "radar.db"
DEFAULT_AUDIT_LOG_PATH = DATA_DIR / "evolution.jsonl"
DEFAULT_SOURCES_PATH = CONFIG_DIR / "sources.yaml"
DEFAULT_PROBES_PATH = CONFIG_DIR / "probes.yaml"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_SYSTEMONE_URL = (
    "https://llm-lvt68ir6yumlm8f8.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/systemone"
)

load_dotenv(PROJECT_ROOT / ".env")


def get_dashscope_api_key() -> str:
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key or "your-dashscope" in api_key:
        raise RuntimeError("未检测到有效的 DASHSCOPE_API_KEY，请在根目录 .env 中配置后重试。")
    return api_key


def get_openai_client() -> OpenAI:
    return OpenAI(
        api_key=get_dashscope_api_key(),
        base_url=os.getenv("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL),
    )


def get_embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding")


def get_decision_model() -> str:
    return os.getenv("DECISION_MODEL", "qwen3.8-max-0902")


def get_systemone_url() -> str:
    return os.getenv("SYSTEMONE_URL", DEFAULT_SYSTEMONE_URL)


def get_triage_model() -> str:
    return os.getenv("TRIAGE_MODEL", "decision-model-preview")


def _normalize_source_entry(raw_entry: Dict[str, Any]) -> Dict[str, Any]:
    entry = dict(raw_entry)
    if "status" not in entry:
        entry["status"] = (
            SourceStatus.ACTIVE if entry.get("enabled", True) else SourceStatus.DISABLED
        )
    ecosystem_key = str(entry.get("ecosystem", "source")).lower()
    adapter_name = str(entry.get("adapter", "unknown"))
    entry.setdefault("id", f"{ecosystem_key}_{adapter_name}")
    entry.setdefault("quarantine_reason", "")
    entry.setdefault("revisit_when", "")
    return entry


def load_sources_config(
    sources_path: Path = DEFAULT_SOURCES_PATH,
    statuses: Optional[Sequence[str]] = (SourceStatus.ACTIVE,),
) -> List[Dict[str, Any]]:
    """加载外部信号源配置；默认仅返回 active 源，传入 statuses=None 返回全部源。"""
    if not sources_path.exists():
        raw_sources: List[Dict[str, Any]] = [
            {
                "adapter": "discourse",
                "ecosystem": "n8n",
                "status": SourceStatus.ACTIVE,
                "base_url": "https://community.n8n.io",
                "pages": 3,
            }
        ]
    else:
        with open(sources_path, "r", encoding="utf-8") as handle:
            config_data = yaml.safe_load(handle) or {}
        raw_sources = config_data.get("sources", [])

    normalized = [_normalize_source_entry(entry) for entry in raw_sources]
    if statuses is None:
        return normalized
    allowed_statuses = {status.lower() for status in statuses}
    return [entry for entry in normalized if entry["status"].lower() in allowed_statuses]


def load_probes_config(probes_path: Path = DEFAULT_PROBES_PATH) -> Dict[str, Dict[str, Any]]:
    """加载外部主动侦察方案配置（如小红书三层主动侦察计划）。"""
    if not probes_path.exists():
        return {}
    with open(probes_path, "r", encoding="utf-8") as handle:
        config_data = yaml.safe_load(handle) or {}
    raw_plans = config_data.get("plans") or {}
    return {str(plan_name): dict(plan_body) for plan_name, plan_body in raw_plans.items() if isinstance(plan_body, dict)}
