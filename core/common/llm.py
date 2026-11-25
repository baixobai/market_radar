from __future__ import annotations

import re
import time
from typing import Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel

SchemaType = TypeVar("SchemaType", bound=BaseModel)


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
    """带重试与代码块剥离的结构化 JSON 模型调用，防止单条抖动中断整批评估。"""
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
    raise RuntimeError(
        f"LLM 结构化输出失败 (model={model}, schema={schema_cls.__name__}): {last_error}"
    )
