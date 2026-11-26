from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "pass"}

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def parse_json_from_text(text: str) -> Dict[str, Any]:
    text = strip_think(text)
    if not text:
        return {}

    def _loads(s: str) -> Optional[Dict[str, Any]]:
        candidates = [s]
        stripped = s.strip()
        if stripped.startswith("{{") and stripped.endswith("}}"):
            candidates.append(stripped[1:-1])
        for candidate in candidates:
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
        return None

    for m in _FENCE_RE.finditer(text):
        got = _loads(m.group(1).strip())
        if got is not None:
            return got
    got = _loads(text)
    if got is not None:
        return got
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        got = _loads(text[start:end + 1])
        if got is not None:
            return got
    return {}


class VLMClient:
    """OpenAI-compatible client for a local vLLM server."""

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: float = 180.0,
        max_concurrency: int = 2,
        qpm: float = 0.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = OpenAI(
            api_key=api_key or "EMPTY", base_url=self.api_base, timeout=timeout,
        )
        self._sem = threading.Semaphore(max(1, max_concurrency))
        self._lock = threading.Lock()
        self._next = 0.0
        self._min_interval = 60.0 / qpm if qpm and qpm > 0 else 0.0
        self.n_calls = 0
        self.n_fail = 0

    def _throttle(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._min_interval
            wait = start - now
        if wait > 0:
            time.sleep(wait)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> Tuple[str, str]:
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
        attempts = [
            dict(extra_body=extra, temperature=temperature, max_tokens=max_tokens),
            dict(temperature=temperature, max_tokens=max_tokens),
            dict(max_tokens=max_tokens),
        ]
        last_err = ""
        with self._sem:
            self._throttle()
            with self._lock:
                self.n_calls += 1
            for kwargs in attempts:
                try:
                    resp = self._client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        **kwargs,
                    )
                    msg = resp.choices[0].message
                    text = strip_think(msg.content or "")
                    finish = str(resp.choices[0].finish_reason or "stop")
                    return text, finish
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    low = last_err.lower()
                    if not any(k in low for k in (
                        "unsupported", "unexpected", "invalid", "extra_body",
                        "temperature", "enable_thinking", "chat_template",
                    )):
                        break
        with self._lock:
            self.n_fail += 1
        return "", last_err or "empty"

    def chat_json(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        retries: int = 1,
        temperature: float = 0.0,
    ) -> Tuple[Dict[str, Any], str, str]:
        raw, finish = self.chat(
            messages, max_tokens=max_tokens, temperature=temperature,
        )
        parsed = parse_json_from_text(raw)
        if parsed or retries <= 0:
            return parsed, raw, finish
        nudge = list(messages)
        nudge.append({
            "role": "user",
            "content": "Your previous reply was not valid JSON. Reply with JSON only.",
        })
        raw, finish = self.chat(nudge, max_tokens=max_tokens, temperature=temperature)
        return parse_json_from_text(raw), raw, finish

    def probe(self) -> List[str]:
        models = self._client.models.list()
        return [m.id for m in models.data]


def json_bool(obj: Dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in obj:
        return default
    return as_bool(obj.get(key))
