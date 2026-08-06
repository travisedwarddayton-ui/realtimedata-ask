"""Thin, replaceable adapter over the local vLLM OpenAI-compatible endpoint.

The rest of the service talks to `chat()` / `stream()` only, so the model behind
this can be swapped (different local model, a hosted one) without touching the
graph. Failures raise LLMUnavailable so callers can fail closed to the human
handoff rather than inventing an answer.
"""

from __future__ import annotations

import logging
from typing import AsyncIterator, List, Dict, Optional

import httpx
from openai import AsyncOpenAI, APIError, APIConnectionError, APITimeoutError

from .config import settings

log = logging.getLogger("ask.llm")


class LLMUnavailable(RuntimeError):
    """The local model could not be reached or produced nothing usable."""


_client: Optional[AsyncOpenAI] = None


def client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_s,
            max_retries=1,
        )
    return _client


async def healthy() -> bool:
    """Cheap liveness probe against the served model list."""
    url = settings.llm_base_url.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=5) as h:
            r = await h.get(url)
            if r.status_code != 200:
                return False
            ids = [m.get("id") for m in r.json().get("data", [])]
            return settings.llm_model in ids
    except Exception:
        return False


async def chat(
    messages: List[Dict[str, str]],
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    stop: Optional[List[str]] = None,
    json_schema: Optional[dict] = None,
    schema_name: str = "result",
) -> str:
    """One completion. With `json_schema`, the server constrains decoding to it,
    so an invalid shape is impossible rather than merely discouraged."""
    extra: Dict[str, object] = {}
    if json_schema is not None:
        extra["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "schema": json_schema},
        }
    try:
        resp = await client().chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=settings.llm_temperature if temperature is None else temperature,
            max_tokens=max_tokens or settings.llm_max_tokens,
            stop=stop,
            **extra,
        )
    except (APIConnectionError, APITimeoutError) as e:
        raise LLMUnavailable(f"local model unreachable: {e}") from e
    except APIError as e:
        raise LLMUnavailable(f"local model error: {e}") from e
    if not resp.choices:
        raise LLMUnavailable("local model returned no choices")
    return (resp.choices[0].message.content or "").strip()


async def stream(
    messages: List[Dict[str, str]],
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    stop: Optional[List[str]] = None,
) -> AsyncIterator[str]:
    try:
        s = await client().chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=settings.llm_temperature if temperature is None else temperature,
            max_tokens=max_tokens or settings.llm_max_tokens,
            stop=stop,
            stream=True,
        )
        async for chunk in s:
            if not chunk.choices:
                continue
            piece = chunk.choices[0].delta.content
            if piece:
                yield piece
    except (APIConnectionError, APITimeoutError) as e:
        raise LLMUnavailable(f"local model unreachable: {e}") from e
    except APIError as e:
        raise LLMUnavailable(f"local model error: {e}") from e
