"""Strict GPT-6.3 Astra client (no fallback, full provenance)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any

import requests

from motion.astra_route import MODEL as MODEL_ID, ENDPOINT, PROVIDER, KEY_ENV
from .cloud_config import configuration_errors


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def require_model_key() -> str:
    errors = configuration_errors([KEY_ENV])
    if errors:
        raise RuntimeError(errors[0])
    return os.environ[KEY_ENV].strip()


def _strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    fence = re.match(r"^```(?:json|javascript|js|ts|tsx)?\s*\n(.*?)\n```$", cleaned, re.S | re.I)
    if fence:
        return fence.group(1).strip()
    return cleaned


def _check_model(stage: str, actual_model: Any) -> None:
    if not isinstance(actual_model, str) or not re.fullmatch(
        re.escape(MODEL_ID) + r"(?:-\d{4,8})?", actual_model, re.I
    ):
        raise RuntimeError(
            f"{stage} returned unexpected model {actual_model!r} (expected {MODEL_ID!r}). No fallback."
        )


def chat_complete(
    *,
    stage: str,
    messages: list[dict[str, Any]],
    json_mode: bool = False,
    max_tokens: int = 16000,
    temperature: float = 0.25,
    timeout: int = 180,
) -> tuple[str, dict[str, Any]]:
    """Call GPT-6.3 Astra with strict model & completion checks."""
    token = require_model_key()
    payload: dict[str, Any] = {
        "model": MODEL_ID,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    payload["provider"] = {"allow_fallbacks": False}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    body_str = json.dumps(payload, ensure_ascii=False)
    body_bytes = body_str.encode("utf-8")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    actual_model: Any = None
    finish_reason: Any = None
    content = ""
    usage: dict[str, Any] = {}
    transient_errors = (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,
    )

    started = time.monotonic()
    retries = []
    for attempt in range(3):
        first_content = None
        try:
            with requests.post(
                ENDPOINT,
                data=body_bytes,
                headers=headers,
                timeout=(15, min(timeout, 120)),
                allow_redirects=False,
                stream=True,
            ) as resp:
                if resp.status_code in (502, 503, 504) and attempt < 2:
                    retries.append(str(resp.status_code))
                    time.sleep(3 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(f"{stage} {PROVIDER} HTTP {resp.status_code}")

                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" not in ctype and not ctype.startswith("text/plain"):
                    data = resp.json()
                    actual_model = data.get("model")
                    choices = data.get("choices") or []
                    if not choices:
                        raise RuntimeError(f"{stage} returned empty choices.")
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason")
                    content = ((choice.get("message") or {}).get("content") or "").strip()
                    usage = data.get("usage") or {}
                else:
                    resp.encoding = "utf-8"
                    parts: list[str] = []
                    actual_model = None
                    finish_reason = None
                    usage = {}
                    saw_chunk = False
                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if isinstance(chunk.get("error"), dict):
                            raise RuntimeError(f"{stage} {PROVIDER} stream error: {chunk['error']}")
                        saw_chunk = True
                        if chunk.get("model"):
                            actual_model = chunk["model"]
                            _check_model(stage, actual_model)
                        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if choices:
                            c0 = choices[0]
                            delta = c0.get("delta") or {}
                            piece = delta.get("content")
                            if piece:
                                if first_content is None:
                                    first_content = time.monotonic()
                                parts.append(piece)
                            if c0.get("finish_reason"):
                                finish_reason = c0["finish_reason"]
                    else:
                        # Some gateways close cleanly between SSE records on disconnect.
                        if saw_chunk and finish_reason is None and actual_model:
                            raise requests.exceptions.ChunkedEncodingError("Premature SSE EOF")
                    if not saw_chunk:
                        raise requests.exceptions.ChunkedEncodingError("Empty SSE stream")
                    content = "".join(parts).strip()
                break
        except transient_errors as exc:
            retries.append(type(exc).__name__)
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            detail = type(exc).__name__
            raise RuntimeError(f"{stage} {PROVIDER} request failed: {detail}") from None
        except requests.RequestException as exc:
            detail = type(exc).__name__
            raise RuntimeError(f"{stage} {PROVIDER} request failed: {detail}") from None

    _check_model(stage, actual_model)

    if finish_reason != "stop":
        raise RuntimeError(
            f"{stage} response incomplete (finish_reason={finish_reason!r}, chars={len(content)})."
        )

    if not content:
        raise RuntimeError(f"{stage} returned empty content.")

    meta = {
        "stage": stage,
        "elapsed_s": round(time.monotonic() - started, 3),
        "first_content_s": round(first_content - started, 3) if first_content is not None else None,
        "retries": retries,
        "provider": PROVIDER,
        "requested_model": MODEL_ID,
        "actual_model": actual_model,
        "finish_reason": finish_reason,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "request_sha256": sha256_text(body_str),
        "response_sha256": sha256_text(content),
    }
    return content, meta


def chat_json(
    *,
    stage: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 8000,
    temperature: float = 0.25,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, meta = chat_complete(
        stage=stage,
        messages=messages,
        json_mode=True,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    cleaned = _strip_code_fence(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{stage} returned invalid JSON: {exc}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{stage} expected a JSON object, got {type(parsed).__name__}")
    return parsed, meta


def chat_code(
    *,
    stage: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 16000,
    temperature: float = 0.25,
) -> tuple[str, dict[str, Any]]:
    raw, meta = chat_complete(
        stage=stage,
        messages=messages,
        json_mode=False,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return _strip_code_fence(raw), meta
