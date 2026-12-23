"""Normalize IDs and crop SVG assets for compositing."""
from __future__ import annotations

import re
from typing import Any
import xml.etree.ElementTree as ET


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
