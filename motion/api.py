"""Qianfan Unlimited-SVG client for prepared reference images."""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .io import svg_tree


QIANFAN_BASE_URL = "https://qianfan.baidubce.com/v2"
QIANFAN_MODEL = "unlimited-svg"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Config:
    """Configuration for a Qianfan image-to-SVG endpoint."""

    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout: float = 900.0
    max_tokens: int = 30000
    backend: str = "qianfan"

    @classmethod
    def for_qianfan(cls, *, timeout=None):
        key = os.environ.get("QIANFAN_API_KEY", "").strip()
        if not key:
            raise ValueError("Set QIANFAN_API_KEY to use the Qianfan backend.")
        return cls(QIANFAN_BASE_URL, QIANFAN_MODEL, key, cls._timeout(timeout), backend="qianfan")

    @staticmethod
    def _timeout(timeout):
        value = timeout if timeout is not None else os.environ.get("UNLIMITED_MOTION_API_TIMEOUT", "900")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("UNLIMITED_MOTION_API_TIMEOUT must be a number") from exc
        if not 0 < value < float("inf"):
            raise ValueError("API timeout must be positive and finite")
        return value

    def public_identity(self):
        """Return cache-safe metadata without exposing the API key."""
        return {
            "backend": self.backend,
            "base_url": self.base_url.rstrip("/"),
            "model": self.model,
        }


def _data_url(path: Path):
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        return "\n".join(chunks)
    return ""


def _extract_text(payload):
    """Accept common Qianfan and simple custom response envelopes."""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {})
        text = _content_text(message.get("content"))
        if text:
            return text
        text = _content_text(choices[0].get("text"))
        if text:
            return text
    for key in ("output_text", "response", "text", "svg"):
        text = _content_text(payload.get(key))
        if text:
            return text
    raise ValueError("API response did not contain model text")


def extract_svg(text):
    """Extract and validate the first complete SVG returned by a model."""
    text = text.strip()
    fenced = re.findall(r"```(?:svg|xml)?\s*(.*?)```", text, flags=re.I | re.S)
    candidates = fenced + [text]
    for candidate in candidates:
        match = re.search(r"<svg\b[\s\S]*?</svg>", candidate, flags=re.I)
        if not match:
            continue
        data = match.group(0).strip().encode("utf-8")
        svg_tree(data)
        return data
    raise ValueError("API model did not return a complete self-contained SVG")


def trace(image, config: Config):
    """Call an Qianfan vision API and return validated SVG bytes."""
    image_part = {"type": "image_url", "image_url": {"url": _data_url(Path(image))}}
    if (config.backend, config.base_url, config.model) != ("qianfan", QIANFAN_BASE_URL, QIANFAN_MODEL) or not config.api_key:
        raise ValueError("Invalid Qianfan configuration")
    content = [image_part, {"type": "text", "text": "<image> SVG:"}]
    open_request = urllib.request.build_opener(NoRedirect()).open
    body = {
        "model": config.model,
        "messages": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "temperature": 0,
        "max_tokens": config.max_tokens,
        "stream": False,
    }
    request = urllib.request.Request(
        QIANFAN_BASE_URL + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}),
        },
        method="POST",
    )
    try:
        with open_request(request, timeout=config.timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        exc.close()
        raise RuntimeError(f"Qianfan HTTP {exc.code}") from None
    except urllib.error.URLError:
        raise RuntimeError("Qianfan connection failed") from None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("API inference returned invalid JSON") from exc
    return extract_svg(_extract_text(payload))
