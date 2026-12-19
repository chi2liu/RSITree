"""Unified OpenAI-compatible LLM client with SQLite response caching and concurrency."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ModelEndpoint:
    name: str
    url: str
    model_id: str
    api_key: str = ""
    extra_body: Optional[Dict[str, Any]] = None
    min_max_tokens: int = 0


def _env_slug(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def resolve_chat_url(model_name: str = "", base_url: Optional[str] = None) -> str:
    slug = _env_slug(model_name) if model_name else ""
    raw = (
        base_url
        or (os.environ.get(f"RSITREE_{slug}_BASE_URL") if slug else None)
        or os.environ.get("OPENAI_BASE_URL")
        or "http://127.0.0.1:8000/v1"
    ).rstrip("/")
    if raw.endswith("/chat/completions"):
        return raw
    return f"{raw}/chat/completions"


def resolve_api_key(model_name: str = "", api_key: Optional[str] = None) -> str:
    slug = _env_slug(model_name) if model_name else ""
    return (
        api_key
        or (os.environ.get(f"RSITREE_{slug}_API_KEY") if slug else None)
        or os.environ.get("OPENAI_API_KEY")
        or ""
    )


def resolve_endpoint(
    model_name: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ModelEndpoint:
    """Resolve any OpenAI-compatible model identifier via environment variables or presets."""
    if model_name in DEFAULT_ENDPOINTS and base_url is None and api_key is None:
        preset = DEFAULT_ENDPOINTS[model_name]
        return ModelEndpoint(
            name=preset.name,
            url=resolve_chat_url(model_name),
            model_id=preset.model_id,
            api_key=resolve_api_key(model_name),
            extra_body=preset.extra_body,
            min_max_tokens=preset.min_max_tokens,
        )
    return ModelEndpoint(
        name=model_name,
        url=resolve_chat_url(model_name, base_url=base_url),
        model_id=model_name,
        api_key=resolve_api_key(model_name, api_key=api_key),
    )


DEFAULT_ENDPOINTS: Dict[str, ModelEndpoint] = {
    "gpt-4o-mini": ModelEndpoint(
        name="gpt-4o-mini",
        url=resolve_chat_url("gpt-4o-mini"),
        model_id="gpt-4o-mini",
        api_key=resolve_api_key("gpt-4o-mini"),
    ),
    "deepseek-chat": ModelEndpoint(
        name="deepseek-chat",
        url=resolve_chat_url("deepseek-chat"),
        model_id="deepseek-chat",
        api_key=resolve_api_key("deepseek-chat"),
    ),
    "qwen3.8-27b": ModelEndpoint(
        name="qwen3.8-27b",
        url=resolve_chat_url("qwen3.8-27b"),
        model_id="qwen3.8-27b",
        api_key=resolve_api_key("qwen3.8-27b"),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "qwen3.6-35b-a3b": ModelEndpoint(
        name="qwen3.6-35b-a3b",
        url=resolve_chat_url("qwen3.6-35b-a3b"),
        model_id="qwen3.6-35b-a3b",
        api_key=resolve_api_key("qwen3.6-35b-a3b"),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "qwen3.5-9b": ModelEndpoint(
        name="qwen3.5-9b",
        url=resolve_chat_url("qwen3.5-9b"),
        model_id="qwen3.5-9b",
        api_key=resolve_api_key("qwen3.5-9b"),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ),
}


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cached: bool = False


class LLMClient:
    def __init__(self, endpoint: ModelEndpoint, cache_db: Optional[str] = None, timeout: int = 60):
        self.endpoint = endpoint
        self.timeout = timeout
        self.cache_db = cache_db
        self._lock = threading.Lock()
        self.call_count = 0
        if cache_db:
            os.makedirs(os.path.dirname(os.path.abspath(cache_db)), exist_ok=True)
            with sqlite3.connect(cache_db) as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS llm_cache (
                        key TEXT PRIMARY KEY,
                        content TEXT,
                        prompt_tokens INTEGER,
                        completion_tokens INTEGER,
                        latency_ms REAL
                    )"""
                )

    def _cache_key(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
        raw = json.dumps(
            {
                "model": self.endpoint.model_id,
                "messages": messages,
                **({} if self.endpoint.model_id.startswith(("claude-", "gpt-")) else {"temperature": temperature}),
                "max_tokens": max_tokens,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _get_cache(self, key: str) -> Optional[LLMResponse]:
        if not self.cache_db:
            return None
        with self._lock, sqlite3.connect(self.cache_db) as conn:
            row = conn.execute(
                "SELECT content, prompt_tokens, completion_tokens, latency_ms FROM llm_cache WHERE key = ?",
                (key,),
            ).fetchone()
            if row:
                return LLMResponse(row[0], row[1], row[2], row[3], cached=True)
        return None

    def _set_cache(self, key: str, resp: LLMResponse) -> None:
        if not self.cache_db:
            return
        with self._lock, sqlite3.connect(self.cache_db) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, content, prompt_tokens, completion_tokens, latency_ms) VALUES (?, ?, ?, ?, ?)",
                (key, resp.content, resp.prompt_tokens, resp.completion_tokens, resp.latency_ms),
            )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        use_cache: bool = True,
    ) -> LLMResponse:
        max_tokens = max(max_tokens, self.endpoint.min_max_tokens)
        key = self._cache_key(messages, temperature, max_tokens)
        if use_cache:
            cached = self._get_cache(key)
            if cached is not None:
                return cached

        body: Dict[str, Any] = {
            "model": self.endpoint.model_id,
            "messages": messages,
            **({} if self.endpoint.model_id.startswith(("claude-", "gpt-")) else {"temperature": temperature}),
            "max_tokens": max_tokens,
        }
        if self.endpoint.extra_body:
            body.update(self.endpoint.extra_body)

        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"

        data = json.dumps(body).encode("utf-8")
        last_err: Optional[Exception] = None
        for attempt in range(4):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(self.endpoint.url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    raw = json.loads(r.read().decode("utf-8"))
                latency_ms = (time.perf_counter() - t0) * 1000.0
                msg = raw["choices"][0]["message"]
                content = msg.get("content") or ""
                usage = raw.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                with self._lock:
                    self.call_count += 1
                resp = LLMResponse(content=content, prompt_tokens=pt, completion_tokens=ct, latency_ms=latency_ms, cached=False)
                if use_cache and content.strip():
                    self._set_cache(key, resp)
                return resp
            except Exception as exc:
                last_err = exc
                time.sleep(1.2 * (attempt + 1))

        raise RuntimeError(f"LLM call failed after retries for {self.endpoint.name} ({self.endpoint.url}): {last_err}")
