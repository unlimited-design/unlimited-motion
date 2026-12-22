"""Qianfan Unlimited-SVG (image -> clean self-contained SVG) integration for Open Motion."""
from __future__ import annotations

import base64
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps
import requests

from .llm import sha256_bytes

QIANFAN_ENDPOINT = "https://qianfan.baidubce.com/v2/chat/completions"
QIANFAN_MODEL = "unlimited-svg"
_QIANFAN_LOCK = threading.Lock()


def require_qianfan_key() -> str:
    key = os.environ.get("QIANFAN_API_KEY", "").strip()
    if not key:
        raise RuntimeError("QIANFAN_API_KEY is missing. Cannot call Qianfan unlimited-svg.")
    return key


def _extract_svg_string(raw_text: str) -> str:
    text = raw_text.strip()
    fenced = re.findall(r"```(?:svg|xml)?\s*(.*?)```", text, flags=re.I | re.S)
    for cand in fenced + [text]:
        m = re.search(r"<svg\b[\s\S]*?</svg>", cand, flags=re.I)
        if m:
            svg_str = m.group(0).strip()
            ET.fromstring(svg_str.encode("utf-8"))
            return svg_str
    raise RuntimeError(f"unlimited-svg did not return a valid <svg>...</svg> (len={len(text)}).")


def _namespace_svg_ids(svg_str: str, prefix: str = "usvg_") -> str:
    """Prefix internal id/url(#...)/href(#...) references so embedded SVG never collides."""
    ids = set(re.findall(r'\bid\s*=\s*"([^"]+)"', svg_str))
    out = svg_str
    for old_id in sorted(ids, key=len, reverse=True):
        if old_id.startswith(prefix):
            continue
        new_id = f"{prefix}{old_id}"
        out = out.replace(f'id="{old_id}"', f'id="{new_id}"')
        out = out.replace(f"url(#{old_id})", f"url(#{new_id})")
        out = out.replace(f'href="#{old_id}"', f'href="#{new_id}"')
        out = out.replace(f'xlink:href="#{old_id}"', f'xlink:href="#{new_id}"')
    return out


def parse_svg_asset(svg_str: str) -> dict[str, Any]:
    """Parse an SVG document into embeddable viewBox + inner markup + compact summary."""
    cleaned = _namespace_svg_ids(svg_str.strip(), prefix="usvg_")
    root = ET.fromstring(cleaned.encode("utf-8"))

    vb_raw = (root.attrib.get("viewBox") or "").strip()
    vb_nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", vb_raw)]
    if len(vb_nums) == 4 and vb_nums[2] > 0 and vb_nums[3] > 0:
        vb_x, vb_y, vb_w, vb_h = vb_nums
    else:
        w_m = re.search(r"\d*\.?\d+", root.attrib.get("width") or "1024")
        h_m = re.search(r"\d*\.?\d+", root.attrib.get("height") or "1024")
        vb_x, vb_y = 0.0, 0.0
        vb_w = float(w_m.group(0)) if w_m else 1024.0
        vb_h = float(h_m.group(0)) if h_m else 1024.0

    # Extract inner content between opening <svg ...> and closing </svg>
    m_inner = re.search(r"<svg\b[^>]*>([\s\S]*)</svg>", cleaned, flags=re.I)
    inner = m_inner.group(1).strip() if m_inner else ""

    path_count = len(re.findall(r"<(?:path|circle|rect|ellipse|polygon|polyline|line)\b", inner, flags=re.I))
    fills = list(dict.fromkeys(re.findall(r'\bfill\s*=\s*"(#[0-9a-fA-F]{3,8})"', inner)))[:12]

    return {
        "viewBox": f"{vb_x:g} {vb_y:g} {vb_w:g} {vb_h:g}",
        "vbX": vb_x,
        "vbY": vb_y,
        "vbW": vb_w,
        "vbH": vb_h,
        "inner": inner,
        "raw_svg": cleaned,
        "byte_size": len(cleaned.encode("utf-8")),
        "path_count": path_count,
        "fills": fills,
    }


def _clip_to_subject(parsed, img):
    """Keep the matte even when the vectorizer paints a full background."""
    import cv2
    import numpy as np

    alpha = np.asarray(img.getchannel("A"))
    mask = (alpha >= 96).astype("uint8")
    if not mask.any() or mask.all():
        raise ValueError("插画去背没有得到有效透明主体，已停止转换")
    # Remove model-painted white backdrops before applying the matte.
    # A clean vector silhouette keeps fine whiskers better than a pixel trace.
    from motion.svg_cleanup import _strip_bg_groups, _strip_leading_backdrops, _deduplicate_svg_paint_ids
    root = ET.fromstring(parsed["raw_svg"])
    if _deduplicate_svg_paint_ids(root):
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        parsed = parse_svg_asset(ET.tostring(root, encoding="unicode"))
    width, height = parsed["vbW"], parsed["vbH"]
    if len(root) > 1:
        removed = _strip_bg_groups(root, width, height)
        if not removed:
            removed, _ = _strip_leading_backdrops(root, width, height)
        if removed:
            ET.register_namespace("", "http://www.w3.org/2000/svg")
            cleaned = parse_svg_asset(ET.tostring(root, encoding="unicode"))
            if cleaned["path_count"]:
                parsed = cleaned
                from motion.svg_motion_ai import raster
                sample = raster(parsed["raw_svg"].encode(), 160, 160)
                coverage = np.asarray(sample.getchannel("A")) > 64
                if .02 < coverage.mean() < .94 and not coverage[::159, ::159].any():
                    return parsed
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    paths = []
    for contour in contours:
        points = cv2.approxPolyDP(contour, .55, True).reshape(-1, 2)
        if len(points) >= 3:
            paths.append("M" + " ".join(f"{x},{y}" for x, y in points) + "Z")
    if not paths:
        raise ValueError("去背轮廓为空")
    transform = (f'translate({parsed["vbX"]} {parsed["vbY"]}) '
                 f'scale({parsed["vbW"]/img.width} {parsed["vbH"]/img.height})')
    return parse_svg_asset(
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="{parsed["viewBox"]}">'
        f'<defs><clipPath id="usvg_subject_matte"><path clip-rule="evenodd" '
        f'transform="{transform}" d="{"".join(paths)}"/></clipPath></defs>'
        f'<g clip-path="url(#usvg_subject_matte)">{parsed["inner"]}</g></svg>'
    )


def trace_image_to_svg(
    image_path: Path,
    out_dir: Path,
    *,
    name: str = "subject",
    timeout: int = 300,
    preserve_alpha: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call Baidu Qianfan `unlimited-svg` to convert an image into a clean vector SVG asset."""
    key = require_qianfan_key()
    src = Path(image_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input image not found: {src}")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Normalize to crisp PNG (max 1024px) for reliable Qianfan inference
    with Image.open(src) as source:
        img = ImageOps.exif_transpose(source).convert("RGBA")
    if preserve_alpha and img.width != img.height:
        # Pad onto a 1:1 transparent square so Qianfan unlimited-svg (which outputs
        # a 1024x1024 square viewBox) never stretches/squishes tall standing characters.
        side = max(img.width, img.height)
        sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        off_x = (side - img.width) // 2
        off_y = side - img.height  # bottom-align so feet sit at y = 1.0 (groundFeet)
        sq.paste(img, (off_x, off_y), img)
        img = sq
    max_dim = 1024
    if max(img.width, img.height) > max_dim:
        scale = max_dim / float(max(img.width, img.height))
        img = img.resize(
            (int(round(img.width * scale)), int(round(img.height * scale))),
            Image.Resampling.LANCZOS,
        )
    prep_png = out_dir / f"{name}.for_usvg.png"
    img.save(prep_png, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(prep_png.read_bytes()).decode("ascii")

    payload = {
        "model": QIANFAN_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "<image> SVG:"},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 30000,
        "stream": False,
    }
    resp = None
    with _QIANFAN_LOCK:
        for attempt in range(5):
            try:
                resp = requests.post(
                    QIANFAN_ENDPOINT,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    timeout=(15, timeout),
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                raise RuntimeError(f"Qianfan unlimited-svg request failed: {exc}") from None

            if resp.status_code == 429 and attempt < 4:
                time.sleep(15 * (attempt + 1))
                continue
            break

    if resp is None or resp.status_code != 200:
        code = resp.status_code if resp is not None else "none"
        raise RuntimeError(f"Qianfan unlimited-svg HTTP {code}")

    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Qianfan unlimited-svg returned empty choices.")
    content = (choices[0].get("message") or {}).get("content") or ""
    if isinstance(content, list):
        content = "\n".join(str(x.get("text", "")) for x in content if isinstance(x, dict))

    svg_str = _extract_svg_string(str(content))
    parsed = parse_svg_asset(svg_str)

    if preserve_alpha:
        parsed = _clip_to_subject(parsed, img)
    out_svg = out_dir / f"{name}.unlimited.svg"
    out_svg.write_text(parsed["raw_svg"], encoding="utf-8")
    parsed["name"] = name
    parsed["path"] = str(out_svg)
    parsed["prep_png"] = str(prep_png)

    meta = {
        "stage": "unlimited_svg",
        "provider": "Qianfan",
        "requested_model": QIANFAN_MODEL,
        "actual_model": data.get("model") or QIANFAN_MODEL,
        "svg_path": str(out_svg),
        "svg_sha256": sha256_bytes(parsed["raw_svg"].encode("utf-8")),
        "path_count": parsed["path_count"],
        "byte_size": parsed["byte_size"],
    }
    return parsed, meta
