"""L3 Automated Visual Semantic Audit using DeepSeek-V4.1-Flash (public/pure-code frames only)."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
from typing import Any

from PIL import Image
import requests

from .llm import sha256_bytes, sha256_text

from motion.astra_route import VISION_MODEL, VISION_KEY_ENV, VISION_PROVIDER, VISION_ENDPOINT

L3_AUDIT_SYSTEM = """你是严格的 2D 动画分镜视觉质检裁判。
你会收到单个分镜的 2×2 关键帧拼图（从左上、右上、左下、右下按时间先后排列，每格左上角标有秒数，底部为该时刻字幕），以及本镜旁白与视觉策划要求。

请严格检查：
1. 画面动作/位置是否与底部字幕和视觉策划匹配？（例如字幕说“探出两只眼睛”时是否真的露出两只眼睛；字幕说“走出几步停在浅水边”时主角是否真的走出来；科学方向/因果是否正确）
2. 有无明显空间遮挡穿帮（如角色错误悬浮在遮挡物正面）、文字重叠、出界或画面空白？

只输出严格 JSON 对象，格式如下：
{
  "verdict": "pass" | "rework",
  "issues": ["仅在 verdict=rework 时列出 1–3 条极具体、可按代码坐标直接修改的问题，每条注明时间码；若 pass 则为空数组 []"]
}
不要吹毛求疵，只有存在明显动作与字幕脱节、主体未现身、严重遮挡穿帮或科学错误时才判 rework。"""


def compose_contact_sheet(frame_paths: list[Path], out_path: Path) -> Path:
    """Tile up to 4 frames into a single crisp 1280x720 2x2 contact sheet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (1280, 720), (16, 20, 28))
    positions = [(0, 0), (640, 0), (0, 360), (640, 360)]
    for path, pos in zip(frame_paths[:4], positions):
        img = Image.open(path).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
        canvas.paste(img, pos)
    canvas.save(out_path, format="PNG")
    return out_path


def audit_shot_strip(
    *,
    shot_id: str,
    narration: str,
    visual_brief: str,
    frame_meta: list[dict[str, Any]],
    strip_png: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Send the 2x2 keyframe contact sheet to DeepSeek-V4.1-Flash for semantic QA."""
    token = os.environ.get(VISION_KEY_ENV, "").strip()
    if not token:
        raise RuntimeError(f"{VISION_KEY_ENV} is missing; cannot run L3 DeepSeek-V4.1-Flash audit.")

    buf = strip_png.with_suffix(".jpg")
    Image.open(strip_png).convert("RGB").save(buf, format="JPEG", quality=88)
    img_bytes = buf.read_bytes()
    b64 = base64.b64encode(img_bytes).decode("ascii")
    frame_desc = "\n".join(
        f"- 格{idx+1} (t={f['t']:.2f}s): 字幕={f.get('subtitle') or '(无字幕)'}"
        for idx, f in enumerate(frame_meta)
    )
    user_text = (
        f"分镜 ID：{shot_id}\n"
        f"旁白：{narration}\n"
        f"视觉策划：{visual_brief}\n"
        f"四格时间码与字幕：\n{frame_desc}\n"
        "请判断该分镜是否通过，并输出严格 JSON。"
    )
    payload = {
        "model": VISION_MODEL,
        "stream": False,
        "enable_thinking": False,
        "max_tokens": 8192,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": L3_AUDIT_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    body = json.dumps(payload, ensure_ascii=False)
    try:
        resp = requests.post(
            VISION_ENDPOINT,
            data=body.encode("utf-8"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            timeout=(10, 90),
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"L3 audit request failed: {type(exc).__name__}") from None

    if resp.status_code != 200:
        raise RuntimeError(f"L3 audit HTTP {resp.status_code}")

    data = resp.json()
    actual_model = data.get("model") or ""
    if not isinstance(actual_model, str) or not re.fullmatch(
        re.escape(VISION_MODEL) + r"(?:-\d{4,8})?", actual_model, re.I
    ):
        raise RuntimeError(f"L3 audit returned unexpected model {actual_model!r} (expected {VISION_MODEL!r}).")

    choice = (data.get("choices") or [{}])[0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError("L3 audit response incomplete")
    msg = choice.get("message") or {}
    raw = (msg.get("content") or "").strip()
    cleaned = raw
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", cleaned, re.S | re.I)
    if fence:
        cleaned = fence.group(1).strip()
    elif "{" in cleaned and "}" in cleaned:
        cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"L3 audit returned non-JSON content ({exc}) finish_reason={choice.get('finish_reason')} keys={list(msg)}"
        ) from None
    verdict = str(parsed.get("verdict") or "rework").lower()
    issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()]
    result = {
        "ok": verdict == "pass" and not issues,
        "verdict": verdict,
        "issues": issues,
        "strip_png": str(strip_png),
        "strip_sha256": sha256_bytes(img_bytes),
    }
    meta = {
        "stage": f"l3_audit:{shot_id}",
        "provider": VISION_PROVIDER,
        "requested_model": VISION_MODEL,
        "actual_model": actual_model,
        "response_sha256": sha256_text(raw),
    }
    return result, meta
