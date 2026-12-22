"""GPT-6.3 native SVG Motion choreographer and deterministic resvg_py + FFmpeg renderer.

Instead of hard-cutting an SVG into fragile rigid cutout-fk bones (which tears
limbs when auto-rigging misses joints), this module:
1. Summarizes the clean SVG structure (viewBox, color palette, top-level layers).
2. Calls `openai/gpt-6.3-astra` via the configured provider to choreograph whole-body Disney
   motion (squash & stretch, anticipation, hop, sway, breathe), safe per-layer
   micro-motion, camera motion, ground shadow, and vector FX particles.
3. Evaluates every frame deterministically in pure SVG, rasterizes in parallel
   with Rust `resvg_py`, and encodes to MP4 / GIF / WebP / WebM via FFmpeg.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from motion.settings import render_env
import tempfile
import threading
import time
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from .io import atomic, raster, write_json

from .astra_route import post_studio_json, MODEL, PROVIDER, KEY_ENV

ASPECT_SIZES = {
    "9:16": (540, 960),
    "3:4": (720, 960),
    "1:1": (720, 720),
    "16:9": (1280, 720),
}

DEFAULT_MOTION_PROMPT = "自然眨眼两次，轻快地歪头微笑，头发微微随动，双手轻柔摆动并伴随细腻光点"

SYSTEM_PROMPT = """你是顶级 2D 原生 SVG 角色动效导演（Hierarchical Native SVG Motion Choreographer）。
底层引擎已经把 SVG 角色的各个图层自动装配成**严格父子联动的层级部件**（保证五官绝不脱离脸部、后发绝不穿帮、手绝不脱离衣袖、双腿稳稳踩地不僵硬摆动）。

你会收到：
1. 一个 SVG 角色的结构摘要：viewBox、主色调、以及当前角色实际可用的层级部件列表 `available_parts`（例如 `upper_body`、`head`、`eyes_blink`、`hair_back`、`arm_near`、`arm_far`、`arm_left`、`arm_right`）；
2. 用户的中文或英文动效要求。

请只输出一个合法 JSON 对象（不要 markdown 代码块，不要解释文字），结构如下：
{
  "title": "简短中文动效标题",
  "mood": "joyful | calm | energetic | dreamy | cool",
  "background": {
    "top": "#hex 顶部渐变色（bg_style=studio 用温暖奶油/柔光浅色，dark 用深邃夜色，transparent 可任意）",
    "bottom": "#hex 底部渐变色",
    "accent": "#hex 柔光光晕色"
  },
  "camera": {
    "zoom": [[0.0, 1.0], [0.5, 1.04], [1.0, 1.0]],
    "pan_x": [[0.0, 0.0], [1.0, 0.0]],
    "pan_y": [[0.0, 0.0], [1.0, 0.0]],
    "tilt_deg": [[0.0, 0.0], [1.0, 0.0]]
  },
  "actor": {
    "pivot": [0.5, 0.96],
    "translate_x": [[0.0, 0.0], [1.0, 0.0]],
    "translate_y": [[0.0, 0.0], [0.42, 0.0], [0.52, -0.07], [0.64, 0.0], [1.0, 0.0]],
    "scale_x": [[0.0, 1.0], [1.0, 1.0]],
    "scale_y": [[0.0, 1.0], [1.0, 1.0]],
    "rotate_deg": [[0.0, 0.0], [1.0, 0.0]],
    "breathe_amp": 0.0,
    "breathe_hz": 0.5,
    "sway_deg": 0.0,
    "sway_hz": 0.4
  },
  "part_motions": {
    "upper_body": {
      "rotate_deg": [[0.0, 0.0], [0.25, -2.5], [0.65, 2.5], [1.0, 0.0]],
      "translate_y": [[0.0, 0.0], [0.25, -3.0], [0.5, 0.0], [0.75, -3.0], [1.0, 0.0]]
    },
    "head": {
      "rotate_deg": [[0.0, 0.0], [0.22, -6.0], [0.52, 5.5], [0.80, -3.0], [1.0, 0.0]],
      "translate_y": [[0.0, 0.0], [0.5, -2.0], [1.0, 0.0]]
    },
    "eyes_blink": {
      "scale_y": [[0.0, 1.0], [0.24, 1.0], [0.27, 0.07], [0.30, 1.0], [0.72, 1.0], [0.75, 0.07], [0.78, 1.0], [1.0, 1.0]]
    },
    "hair_back": {
      "rotate_deg": [[0.0, 0.0], [0.28, 4.0], [0.58, -3.8], [0.85, 2.2], [1.0, 0.0]]
    }
  },
  "ground_shadow": {
    "enabled": true,
    "color": "#262320",
    "opacity": 0.18
  },
  "fx": [
    {
      "type": "sparkles | stars | hearts | confetti | rings | floating_dots | halo",
      "count": 8,
      "colors": ["#fbbf24", "#f472b6", "#38bdf8"],
      "start_frac": 0.05,
      "end_frac": 0.95,
      "speed": 1.0,
      "size": 1.0
    }
  ]
}

关键动画审美与硬约束（务必严格遵守）：
1. **舒展自然、禁止高频抽搐**：5 秒视频内只设计 **2~3 个清晰优雅的表演节拍**（每个动作起落间隔至少 `0.12~0.25` 归一化时间，即 0.6~1.2 秒），**严禁**每隔 0.04 就上下抖动或机械高频往复！
2. **禁止整体果冻变形**：`actor.scale_x`、`actor.scale_y` 保持 `1.0`，`actor.breathe_amp` 为 `0.0`。如需轻跳，用 `actor.translate_y` 做 1~2 次干净利落的抛物线起落（峰值 `-0.06` ~ `-0.11`），不要把角色推到画外。
3. **只编排 `available_parts` 中实际存在的部件**：
   - `upper_body`：驱动躯干+头部+手臂整体微幅呼吸与摇摆（`rotate_deg` 建议 ±2°~±4°，`translate_y` 建议 -4~+2 viewBox 像素）。
   - `head`：相对躯干的独立歪头/点头（`rotate_deg` 建议 ±4°~±8°），引擎会自动锁死脸/五官/耳/前发/后发绝不错位。
   - `eyes_blink`：仅填写 `scale_y`（`1.0 -> 0.07 -> 1.0`），5 秒内自然眨眼 2 次即可。
   - `hair_back`：相对头部的滞后飘动（比 `head` 晚 0.05~0.08，方向相反，幅度 ±2.5°~±5°），营造柔和二次运动。
   - `arm_near` / `arm_far` / `arm_left` / `arm_right`（若存在）：围绕肩关节轻柔摆臂或招手（`rotate_deg` 建议 ±6°~±14°）。
4. 所有关键帧时间 `0.0~1.0` 单调递增，首尾平滑归零形成自然循环。
5. `fx` 最多 2 组、数量克制（6~10 个），点缀氛围即可，绝不遮挡脸部。"""


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    vb = (root.attrib.get("viewBox") or root.attrib.get("viewbox") or "").strip()
    if vb:
        parts = [float(x) for x in re.split(r"[\s,]+", vb) if x]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return parts[0], parts[1], parts[2], parts[3]
    def _num(val, default):
        m = re.search(r"[\d.]+", str(val or ""))
        return float(m.group(0)) if m else default
    return 0.0, 0.0, _num(root.attrib.get("width"), 512.0), _num(root.attrib.get("height"), 512.0)


def _estimate_element_bbox(el: ET.Element, vb: tuple[float, float, float, float]) -> list[float]:
    """Estimate [x0, y0, x1, y1] of an SVG group from numeric coordinates in its drawable descendants."""
    vx, vy, vw, vh = vb
    xs: list[float] = []
    ys: list[float] = []
    for node in el.iter():
        tag = node.tag.rsplit("}", 1)[-1] if "}" in node.tag else node.tag
        if tag in ("circle", "ellipse"):
            try:
                cx = float(node.get("cx") or 0)
                cy = float(node.get("cy") or 0)
                rx = float(node.get("rx") or node.get("r") or 0)
                ry = float(node.get("ry") or node.get("r") or 0)
                xs.extend([cx - rx, cx + rx])
                ys.extend([cy - ry, cy + ry])
            except ValueError:
                pass
        elif tag == "rect":
            try:
                x = float(node.get("x") or 0)
                y = float(node.get("y") or 0)
                w = float(node.get("width") or 0)
                h = float(node.get("height") or 0)
                xs.extend([x, x + w])
                ys.extend([y, y + h])
            except ValueError:
                pass
        elif tag in ("polygon", "polyline"):
            nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", node.get("points") or "")]
            xs.extend(nums[0::2])
            ys.extend(nums[1::2])
        elif tag == "path":
            d_str = node.get("d") or ""
            # Extract absolute M/L/C/Q/S/T coordinate pairs cleanly
            for m in re.finditer(r"([MLCQST])\s*([^A-Za-z]+)", d_str):
                nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", m.group(2))]
                xs.extend(nums[0::2])
                ys.extend(nums[1::2])
    if xs and ys:
        x0 = max(vx, min(xs))
        x1 = min(vx + vw, max(xs))
        y0 = max(vy, min(ys))
        y1 = min(vy + vh, max(ys))
        if x1 > x0 and y1 > y0:
            return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
    return [round(vx, 1), round(vy, 1), round(vx + vw, 1), round(vy + vh, 1)]


def classify_svg_parts(layers: list[dict], vb: tuple[float, float, float, float]) -> dict:
    """Group flat SVG <g id=...> layers into a safe hierarchical part rig preserving z-order."""
    vx, vy, vw, vh = vb
    slots: dict[str, list[dict]] = {
        "torso": [],
        "head_part": [],
        "eyes": [],
        "hair_back": [],
        "arm_near": [],
        "arm_far": [],
        "arm_left": [],
        "arm_right": [],
        "legs_ground": [],
    }
    for item in layers:
        lid = str(item.get("id") or "").strip().lower()
        if not lid:
            continue
        if re.search(r"(^|[-_])eyes?($|[-_])", lid) and "brow" not in lid:
            slots["eyes"].append(item)
        elif re.search(r"(back[-_]?hair|hair[-_]?back|ponytail|braid)", lid):
            slots["hair_back"].append(item)
        elif re.search(r"(^|[-_])near[-_]?(arm|sleeve|hand)", lid):
            slots["arm_near"].append(item)
        elif re.search(r"(^|[-_])far[-_]?(arm|sleeve|hand)", lid):
            slots["arm_far"].append(item)
        elif re.search(r"(^|[-_])(left|l)[-_]?(arm|sleeve|hand)", lid):
            slots["arm_left"].append(item)
        elif re.search(r"(^|[-_])(right|r)[-_]?(arm|sleeve|hand)", lid):
            slots["arm_right"].append(item)
        elif re.search(r"(^|[-_])(clothing|neck)($|[-_])", lid):
            slots["torso"].append(item)
        elif re.search(r"(face|head|(^|[-_])ears?($|[-_])|brow|mouth|muzzle|snout|whiskers?|nose|cheek|blush|facial|front[-_]?hair|hair[-_]?front|bang|glass|hat|crown|hairpin)", lid):
            slots["head_part"].append(item)
        elif re.search(r"(legs?|shoes?|sneakers?|boots?|feet|foot|pants|trousers|socks?)", lid):
            slots["legs_ground"].append(item)
        elif re.search(r"(jacket|shirt|collar|neck|torso|chest|coat|sweater|hoodie|top|vest|tie|dress|skirt|waist|body|hands?|arms?|sleeves?)", lid):
            slots["torso"].append(item)

    def _union_bbox(items: list[dict]) -> list[float] | None:
        if not items:
            return None
        x0 = min(it["bbox"][0] for it in items)
        y0 = min(it["bbox"][1] for it in items)
        x1 = max(it["bbox"][2] for it in items)
        y1 = max(it["bbox"][3] for it in items)
        return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]

    face_items = [it for it in slots["head_part"] if "face" in it["id"].lower()] or slots["head_part"]
    head_bb = _union_bbox(face_items)
    torso_bb = _union_bbox(slots["torso"])
    eyes_bb = _union_bbox(slots["eyes"])

    pivots: dict[str, list[float]] = {}
    if torso_bb:
        pivots["upper_body"] = [round(0.5 * (torso_bb[0] + torso_bb[2]), 1), round(torso_bb[3], 1)]
    else:
        pivots["upper_body"] = [round(vx + vw * 0.5, 1), round(vy + vh * 0.72, 1)]

    if head_bb:
        pivots["head"] = [round(0.5 * (head_bb[0] + head_bb[2]), 1), round(head_bb[3], 1)]
    else:
        pivots["head"] = [round(vx + vw * 0.5, 1), round(vy + vh * 0.42, 1)]

    if eyes_bb:
        pivots["eyes_blink"] = [round(0.5 * (eyes_bb[0] + eyes_bb[2]), 1), round(0.5 * (eyes_bb[1] + eyes_bb[3]), 1)]

    if slots["hair_back"]:
        if head_bb:
            pivots["hair_back"] = [pivots["head"][0], round(head_bb[1] + 0.25 * (head_bb[3] - head_bb[1]), 1)]
        else:
            hb_bb = _union_bbox(slots["hair_back"])
            pivots["hair_back"] = [round(0.5 * (hb_bb[0] + hb_bb[2]), 1), round(hb_bb[1] + 0.2 * (hb_bb[3] - hb_bb[1]), 1)]

    torso_cx = pivots["upper_body"][0]
    for arm_key in ("arm_near", "arm_far", "arm_left", "arm_right"):
        if slots[arm_key]:
            abb = _union_bbox(slots[arm_key])
            acx = 0.5 * (abb[0] + abb[2])
            aw = max(1.0, abb[2] - abb[0])
            ah = max(1.0, abb[3] - abb[1])
            # For outstretched front arms, anchor pivot at the inner-top shoulder corner
            if arm_key in ("arm_left", "arm_right") and aw > ah * 0.55:
                px = (abb[2] - 0.12 * aw) if acx < torso_cx else (abb[0] + 0.12 * aw)
            else:
                px = acx
            pivots[arm_key] = [round(px, 1), round(abb[1] + 0.14 * ah, 1)]

    available_parts = []
    if slots["torso"] or slots["head_part"]:
        available_parts.append("upper_body")
    if slots["head_part"] or slots["eyes"]:
        available_parts.append("head")
    if slots["eyes"]:
        available_parts.append("eyes_blink")
    if slots["hair_back"]:
        available_parts.append("hair_back")
    for arm_key in ("arm_near", "arm_far", "arm_left", "arm_right"):
        if slots[arm_key]:
            available_parts.append(arm_key)

    return {
        "slots": {k: [it["id"] for it in v] for k, v in slots.items()},
        "pivots": pivots,
        "available_parts": available_parts,
    }


def isolated_object_svg(root: ET.Element, child: ET.Element) -> bytes:
    """Keep shared paints and symbols while measuring a single item in scene coordinates."""
    doc = ET.Element(root.tag, root.attrib)
    doc.extend(el for el in root if el.tag.rsplit("}", 1)[-1] in {"defs", "style"})
    doc.append(child)
    return ET.tostring(doc, encoding="utf-8")


def _object_bounds(root, child, vb):
    vx, vy, vw, vh = vb
    scale = 768 / max(vw, vh)
    w, h = max(1, round(vw * scale)), max(1, round(vh * scale))
    bounds = raster(isolated_object_svg(root, child), w, h).getchannel("A").getbbox()
    if not bounds:
        raise ValueError(f"Empty SVG object: {child.get('id')}")
    x0, y0, x1, y1 = bounds
    return [round(x, 1) for x in (vx + x0 * vw / w, vy + y0 * vh / h,
                                  vx + x1 * vw / w, vy + y1 * vh / h)]


def summarize_svg_for_director(svg_bytes: bytes, *, analysis=None) -> dict:
    """Extract compact structural metadata, nested <g id=...> layers & hierarchical parts for GPT-6.3."""
    text = svg_bytes.decode("utf-8", errors="replace")
    root = ET.fromstring(text)
    vx, vy, vw, vh = _parse_viewbox(root)
    fills = re.findall(r'fill="(#[0-9a-fA-F]{3,8})"', text)
    counts: dict[str, int] = {}
    for c in fills:
        cl = c.lower()
        if cl in ("#fff", "#ffffff", "#000", "#000000"):
            continue
        counts[cl] = counts.get(cl, 0) + 1
    top_colors = [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:8]]
    path_count = len(re.findall(r"<(?:path|circle|ellipse|rect|polygon)\b", text))

    layers = []
    seen_ids = set()
    from .svg_portrait import layer_groups, measure
    ancestors = {}
    for child, parents in layer_groups(root):
        if len(layers) >= 24:
            break
        tag = child.tag.rsplit("}", 1)[-1] if "}" in child.tag else child.tag
        gid = (child.get("id") or "").strip()
        if tag == "g" and gid and gid not in seen_ids:
            seen_ids.add(gid)
            vb = (vx, vy, vw, vh)
            if re.match(r"^(?:t\d+-)?obj-", gid):
                bb = _object_bounds(root, child, vb)
            elif parents:
                bb = measure(root, child, parents, vb)
                if not bb:
                    continue
                transform = " ".join(p.get("transform", "") for p in parents).strip()
                if transform:
                    from .svg_skin import _matrix
                    import numpy as np
                    matrix = _matrix(transform)
                    if abs(np.linalg.det(matrix)) < 1e-9:
                        continue
                    def svg_matrix(m):
                        return "matrix(" + " ".join(f"{v:.9g}" for v in m[:2].T.flat) + ")"
                    ancestors[gid] = [svg_matrix(matrix), svg_matrix(np.linalg.inv(matrix))]
            else:
                bb = _estimate_element_bbox(child, vb)
            layers.append({
                "id": gid,
                "bbox": bb,
                "center": [round(0.5 * (bb[0] + bb[2]), 1), round(0.5 * (bb[1] + bb[3]), 1)],
            })
    part_rig = classify_svg_parts(layers, (vx, vy, vw, vh))
    if ancestors:
        part_rig["ancestors"] = ancestors
    if analysis:
        from .svg_skin import locate_head
        locate_head(part_rig, (vx, vy, vw, vh), analysis, layers)
    return {
        "viewBox": [round(vx, 2), round(vy, 2), round(vw, 2), round(vh, 2)],
        "aspect": round(vw / max(1.0, vh), 3),
        "path_count": path_count,
        "palette": top_colors,
        "layers": layers[:24],
        "available_parts": part_rig["available_parts"],
        "part_rig": part_rig,
    }


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _sanitize_track(raw, lo: float, hi: float, default_val: float) -> list[list[float]]:
    if not isinstance(raw, list) or not raw:
        return [[0.0, default_val], [1.0, default_val]]
    pts = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                t = _clamp(float(item[0]), 0.0, 1.0)
                v = _clamp(float(item[1]), lo, hi)
                pts.append([round(t, 4), round(v, 4)])
            except (TypeError, ValueError):
                continue
    if not pts:
        return [[0.0, default_val], [1.0, default_val]]
    pts.sort(key=lambda p: p[0])
    # Deduplicate identical timestamps
    dedup = []
    for p in pts:
        if dedup and abs(p[0] - dedup[-1][0]) < 1e-4:
            dedup[-1] = p
        else:
            dedup.append(p)
    if dedup[0][0] > 0.0:
        dedup.insert(0, [0.0, dedup[0][1]])
    if dedup[-1][0] < 1.0:
        dedup.append([1.0, dedup[-1][1]])
    return dedup


def _sanitize_hex(val, fallback: str) -> str:
    if isinstance(val, str) and re.fullmatch(r"#[0-9a-fA-F]{3,8}", val.strip()):
        return val.strip()
    return fallback


def validate_motion_plan(
    raw: dict,
    bg_style: str = "studio",
    svg_summary: dict | None = None,
    *,
    allow_object_dynamics: bool = False,
) -> dict:
    """Validate and clamp a GPT-6.3 native per-layer SVG Motion plan (no jelly squash)."""
    if not isinstance(raw, dict):
        raise ValueError("SVG Motion plan must be a JSON object")

    bg_defaults = {
        "studio": ("#f8f5f0", "#ebe4dc", "#fde68a"),
        "mountain": ("#dbeafe", "#fef3c7", "#93c5fd"),
        "dark": ("#141624", "#1f2338", "#818cf8"),
        "transparent": ("#ffffff", "#ffffff", "#fbbf24"),
    }.get(bg_style, ("#f8f5f0", "#ebe4dc", "#fde68a"))

    bg_in = raw.get("background") if isinstance(raw.get("background"), dict) else {}
    background = {
        "top": _sanitize_hex(bg_in.get("top"), bg_defaults[0]),
        "bottom": _sanitize_hex(bg_in.get("bottom"), bg_defaults[1]),
        "accent": _sanitize_hex(bg_in.get("accent"), bg_defaults[2]),
    }

    cam_in = raw.get("camera") if isinstance(raw.get("camera"), dict) else {}
    camera = {
        "zoom": _sanitize_track(cam_in.get("zoom"), 0.90, 1.22, 1.0),
        "pan_x": _sanitize_track(cam_in.get("pan_x"), -0.10, 0.10, 0.0),
        "pan_y": _sanitize_track(cam_in.get("pan_y"), -0.10, 0.10, 0.0),
        "tilt_deg": _sanitize_track(cam_in.get("tilt_deg"), -5.0, 5.0, 0.0),
    }

    act_in = raw.get("actor") if isinstance(raw.get("actor"), dict) else {}
    piv = act_in.get("pivot")
    if isinstance(piv, (list, tuple)) and len(piv) == 2:
        pivot = [_clamp(float(piv[0]), 0.3, 0.7), _clamp(float(piv[1]), 0.5, 1.0)]
    else:
        pivot = [0.5, 0.96]

    # Lock whole-actor scale to 1.0 for humanoid characters; allow mild product dynamics for objects.
    if allow_object_dynamics:
        actor = {
            "pivot": pivot,
            "translate_x": _sanitize_track(act_in.get("translate_x"), -0.18, 0.18, 0.0),
            "translate_y": _sanitize_track(act_in.get("translate_y"), -0.18, 0.14, 0.0),
            "scale_x": _sanitize_track(act_in.get("scale_x"), 0.88, 1.12, 1.0),
            "scale_y": _sanitize_track(act_in.get("scale_y"), 0.88, 1.12, 1.0),
            "rotate_deg": _sanitize_track(act_in.get("rotate_deg"), -14.0, 14.0, 0.0),
            "breathe_amp": round(_clamp(float(act_in.get("breathe_amp", 0.012) or 0.0), 0.0, 0.03), 4),
            "breathe_hz": round(_clamp(float(act_in.get("breathe_hz", 0.5) or 0.5), 0.2, 1.5), 3),
            "sway_deg": round(_clamp(float(act_in.get("sway_deg", 2.0) or 0.0), 0.0, 6.0), 3),
            "sway_hz": round(_clamp(float(act_in.get("sway_hz", 0.4) or 0.4), 0.15, 1.2), 3),
        }
    else:
        actor = {
            "pivot": pivot,
            "translate_x": _sanitize_track(act_in.get("translate_x"), -0.18, 0.18, 0.0),
            "translate_y": _sanitize_track(act_in.get("translate_y"), -0.18, 0.12, 0.0),
            "scale_x": [[0.0, 1.0], [1.0, 1.0]],
            "scale_y": [[0.0, 1.0], [1.0, 1.0]],
            "rotate_deg": _sanitize_track(act_in.get("rotate_deg"), -8.0, 8.0, 0.0),
            "breathe_amp": 0.0,
            "breathe_hz": 0.5,
            "sway_deg": 0.0,
            "sway_hz": 0.4,
        }

    vb = (svg_summary or {}).get("viewBox") or [0.0, 0.0, 512.0, 512.0]
    vx, vy, vw, vh = float(vb[0]), float(vb[1]), max(1.0, float(vb[2])), max(1.0, float(vb[3]))
    known_layers = {item["id"]: item for item in (svg_summary or {}).get("layers", []) if isinstance(item, dict) and item.get("id")}
    layer_motions = []
    for lm in (raw.get("layer_motions") or [])[:24]:
        if not isinstance(lm, dict):
            continue
        lid = str(lm.get("id") or "").strip()
        if not lid or (known_layers and lid not in known_layers):
            continue
        default_center = known_layers[lid]["center"] if lid in known_layers else [vx + vw * 0.5, vy + vh * 0.5]
        lpiv = lm.get("pivot")
        if isinstance(lpiv, (list, tuple)) and len(lpiv) == 2:
            try:
                lpivot = [
                    round(_clamp(float(lpiv[0]), vx - vw * 0.2, vx + vw * 1.2), 2),
                    round(_clamp(float(lpiv[1]), vy - vh * 0.2, vy + vh * 1.2), 2),
                ]
            except (TypeError, ValueError):
                lpivot = list(default_center)
        else:
            lpivot = list(default_center)
        max_shift = max(vw, vh) * 0.14
        layer_motions.append({
            "id": lid,
            "pivot": lpivot,
            "translate_x": _sanitize_track(lm.get("translate_x"), -max_shift, max_shift, 0.0),
            "translate_y": _sanitize_track(lm.get("translate_y"), -max_shift, max_shift, 0.0),
            "rotate_deg": _sanitize_track(lm.get("rotate_deg"), -22.0, 22.0, 0.0),
            "scale_x": _sanitize_track(lm.get("scale_x"), 0.75, 1.25, 1.0),
            "scale_y": _sanitize_track(lm.get("scale_y"), 0.04, 1.25, 1.0),
            "opacity": _sanitize_track(lm.get("opacity"), 0.0, 1.0, 1.0),
        })

    sh_in = raw.get("ground_shadow") if isinstance(raw.get("ground_shadow"), dict) else {}
    ground_shadow = {
        "enabled": bool(sh_in.get("enabled", bg_style != "transparent")),
        "color": _sanitize_hex(sh_in.get("color"), "#262320"),
        "opacity": _clamp(sh_in.get("opacity", 0.18), 0.0, 0.45),
    }

    allowed_fx = {"sparkles", "stars", "hearts", "confetti", "rings", "floating_dots", "halo"}
    fx_list = []
    for item in (raw.get("fx") or [])[:4]:
        if not isinstance(item, dict):
            continue
        ftype = str(item.get("type") or "sparkles").strip().lower()
        if ftype not in allowed_fx:
            ftype = "sparkles"
        colors = [_sanitize_hex(c, "#fbbf24") for c in (item.get("colors") or []) if isinstance(c, str)]
        if not colors:
            colors = ["#fbbf24", "#f472b6", "#38bdf8"]
        fx_list.append({
            "type": ftype,
            "count": int(_clamp(item.get("count", 10), 2, 24)),
            "colors": colors[:5],
            "start_frac": _clamp(item.get("start_frac", 0.0), 0.0, 0.95),
            "end_frac": _clamp(item.get("end_frac", 1.0), 0.05, 1.0),
            "speed": _clamp(item.get("speed", 1.0), 0.25, 2.5),
            "size": _clamp(item.get("size", 1.0), 0.5, 2.0),
        })

    part_rig = (svg_summary or {}).get("part_rig") if isinstance(svg_summary, dict) else None
    avail_parts = set((part_rig or {}).get("available_parts") or [])
    raw_pm = raw.get("part_motions") if isinstance(raw.get("part_motions"), dict) else {}
    part_motions: dict[str, dict] = {}
    max_ub_ty = max(6.0, vh * 0.015)
    max_hd_ty = max(5.0, vh * 0.012)
    for pkey, pval in raw_pm.items():
        if not isinstance(pval, dict):
            continue
        if avail_parts and pkey not in avail_parts:
            continue
        if pkey == "upper_body":
            part_motions[pkey] = {
                "rotate_deg": _sanitize_track(pval.get("rotate_deg"), -6.0, 6.0, 0.0),
                "translate_y": _sanitize_track(pval.get("translate_y"), -max_ub_ty, max_ub_ty, 0.0),
            }
        elif pkey == "head":
            part_motions[pkey] = {
                "rotate_deg": _sanitize_track(pval.get("rotate_deg"), -10.0, 10.0, 0.0),
                "translate_y": _sanitize_track(pval.get("translate_y"), -max_hd_ty, max_hd_ty, 0.0),
            }
        elif pkey == "eyes_blink":
            part_motions[pkey] = {
                "scale_y": _sanitize_track(pval.get("scale_y"), 0.06, 1.0, 1.0),
            }
        elif pkey == "hair_back":
            part_motions[pkey] = {
                "rotate_deg": _sanitize_track(pval.get("rotate_deg"), -6.0, 6.0, 0.0),
            }
        elif pkey in ("arm_near", "arm_far", "arm_left", "arm_right"):
            part_motions[pkey] = {
                "rotate_deg": _sanitize_track(pval.get("rotate_deg"), -16.0, 16.0, 0.0),
            }

    return {
        "schema": "unlimited-motion.svg-motion.v3" if part_motions else "unlimited-motion.svg-motion.v2",
        "title": str(raw.get("title") or "SVG 动效").strip()[:40],
        "mood": str(raw.get("mood") or "joyful").strip().lower(),
        "background": background,
        "camera": camera,
        "actor": actor,
        "part_motions": part_motions,
        "part_rig": part_rig if part_motions else None,
        "layer_motions": [] if part_motions else layer_motions,
        "ground_shadow": ground_shadow,
        "fx": fx_list,
    }


def direct_svg_motion_with_gpt(
    svg_bytes: bytes,
    prompt: str,
    *,
    duration: float = 5.0,
    aspect: str = "9:16",
    bg_style: str = "studio",
    analysis: dict | None = None,
    kind: str = "human",
) -> tuple[dict, dict]:
    """Call openai/gpt-6.3-astra via the configured provider to choreograph native SVG Motion."""
    kind_norm = str(kind or "").strip().lower()
    if kind_norm == "object":
        return direct_object_motion_with_gpt(
            svg_bytes,
            prompt,
            duration=duration,
            aspect=aspect,
            bg_style=bg_style,
            analysis=analysis,
        )
    if kind_norm == "multi-object":
        return direct_multi_object_motion_with_gpt(
            svg_bytes,
            prompt,
            duration=duration,
            aspect=aspect,
            bg_style=bg_style,
            analysis=analysis,
        )

    token = os.environ.get(KEY_ENV, "").strip()
    if not token or not re.fullmatch(r"[!-~]+", token) or '"' in token or "\\" in token:
        raise RuntimeError(f"缺少有效的 {KEY_ENV}，无法调用 GPT-6.3 编排 SVG 动效。")

    summary = summarize_svg_for_director(svg_bytes, analysis=analysis)
    director_summary = {
        "viewBox": summary["viewBox"],
        "aspect": summary["aspect"],
        "path_count": summary["path_count"],
        "palette": summary["palette"],
        "available_parts": summary.get("available_parts") or [],
    }
    w, h = ASPECT_SIZES.get(aspect, (540, 960))
    user_payload = {
        "recognition": analysis,
        "motion_prompt": (prompt or "").strip() or DEFAULT_MOTION_PROMPT,
        "kind": kind,
        "duration_sec": round(float(duration), 2),
        "canvas": {"width": w, "height": h, "aspect": aspect},
        "bg_style": bg_style,
        "svg_summary": director_summary,
    }
    body_dict = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "stream": False,
        "max_tokens": 16000,
        "response_format": {"type": "json_object"},
        "temperature": 0.3,
    }
    body_str = json.dumps(body_dict, ensure_ascii=False)
    t0 = time.perf_counter()
    payload = post_studio_json(body_str, token, 120)
    elapsed = round(time.perf_counter() - t0, 3)
    actual = payload.get("model")
    if not isinstance(actual, str) or not re.fullmatch(re.escape(MODEL) + r"(?:-\d{4,8})?", actual, re.I):
        raise RuntimeError(f"返回模型不符（期望 {MODEL}，实际 {actual}），已停止。")

    choice = payload["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError(f"GPT-6.3 输出未完整结束 ({choice.get('finish_reason')})")

    raw_text = (choice["message"].get("content") or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text)
    parsed = json.loads(cleaned)
    plan = validate_motion_plan(parsed, bg_style=bg_style, svg_summary=summary)
    plan["planner"] = actual
    plan["motion_prompt"] = user_payload["motion_prompt"]

    route = {
        "stage": "svg-motion-director",
        "provider": PROVIDER, "requested": MODEL,
        "actual": actual,
        "elapsed_seconds": elapsed,
        "request_sha256": _digest(body_str.encode("utf-8")),
        "response_sha256": _digest(raw_text.encode("utf-8")),
        "completion_tokens": (payload.get("usage") or {}).get("completion_tokens"),
    }
    return plan, route


DEFAULT_OBJECT_MOTION_PROMPT = "物品优雅悬浮并伴随轻柔呼吸微动与轻微左右摇摆，镜头缓慢推近，周围散发柔和光环与闪烁星光"

OBJECT_SVG_SYSTEM_PROMPT = """你是顶级矢量插画与图标设计师（SVG Craft Artist）。
根据用户的中文或英文物品描述，直接输出一个精致、干净、层次分明的原生 SVG 对象（透明背景，绝不画整画布底色矩形）。

硬性要求：
1. 只输出纯 JSON 对象：{"title": "简短中文物品名", "svg": "<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 512 512\\" width=\\"512\\" height=\\"512\\">...</svg>"}。
2. SVG 必须使用 viewBox="0 0 512 512"，主体居中、四周留白约 12%，背景完全透明（禁止全画布 <rect> 背景）。
3. 必须使用丰富的 <defs> 线性/径向渐变、柔和阴影和高光细节（15 到 45 个干净矢量图形：path / circle / ellipse / rect / polygon），轮廓圆润高级，有真实立体质感与视觉焦点。
4. 严禁外部链接、严禁 <image>、严禁 <script>、严禁 <foreignObject>、严禁中文 <text>（纯视觉物体图形）。
5. 确保 XML 语法 100% 合法，所有属性引号闭合，所有 url(#id) 均在 <defs> 中定义。"""

OBJECT_MOTION_SYSTEM_PROMPT = """你是顶级产品与物品 2D 矢量动效导演（Object SVG Motion Choreographer）。
你会收到一个透明底 SVG 物品的结构摘要（viewBox、主色调、画布尺寸、时长、背景风格）和用户的动效要求。
请围绕「物品/产品展示」的审美（而非人物走路），只输出一个合法 JSON 对象（不要 markdown 代码块），结构与标准 SVG Motion 协议完全一致：
{
  "title": "简短中文动效标题",
  "mood": "calm | joyful | energetic | dreamy | cool",
  "background": {"top": "#hex", "bottom": "#hex", "accent": "#hex"},
  "camera": {
    "zoom": [[0.0, 0.96], [0.5, 1.06], [1.0, 0.96]],
    "pan_x": [[0.0, 0.0], [1.0, 0.0]],
    "pan_y": [[0.0, 0.0], [1.0, 0.0]],
    "tilt_deg": [[0.0, 0.0], [1.0, 0.0]]
  },
  "actor": {
    "pivot": [0.5, 0.55],
    "translate_x": [[0.0, 0.0], [1.0, 0.0]],
    "translate_y": [[0.0, 0.0], [0.25, -0.08], [0.5, 0.0], [0.75, -0.08], [1.0, 0.0]],
    "scale_x": [[0.0, 1.0], [0.25, 1.03], [0.5, 0.98], [0.75, 1.03], [1.0, 1.0]],
    "scale_y": [[0.0, 1.0], [0.25, 0.98], [0.5, 1.03], [0.75, 0.98], [1.0, 1.0]],
    "rotate_deg": [[0.0, 0.0], [0.25, -5.0], [0.75, 5.0], [1.0, 0.0]],
    "breathe_amp": 0.014,
    "breathe_hz": 0.5,
    "sway_deg": 2.2,
    "sway_hz": 0.4
  },
  "ground_shadow": {"enabled": true, "color": "#1e2230", "opacity": 0.22},
  "fx": [
    {"type": "halo | rings | sparkles | stars | floating_dots | confetti | hearts", "count": 10, "colors": ["#fbbf24", "#38bdf8"], "start_frac": 0.0, "end_frac": 1.0, "speed": 0.9, "size": 1.0}
  ]
}
关键约束：
- 物品悬浮/摇摆时 pivot 放在 [0.5, 0.55]~[0.5, 0.85]；落地弹跳时 pivot 放在 [0.5, 0.95]。
- 所有关键帧时间 0.0~1.0 单调递增，首尾平滑循环。
- bg_style=dark 时用高级深色渐变（如 #0f172a -> #1e1b4b），studio 用干净奶油/浅灰棚拍光（如 #f8f6f2 -> #eae5dd）。
- fx 最多 3 组，突出物品高级感与主体氛围。"""


IMAGE_TO_SVG_SYSTEM_PROMPT = """你是顶级 2D 矢量插画师与角色动画分件专家（Image-to-SVG Vectorizer）。
你会收到一张输入图片（人物、动物或器物），请高保真地将画面主体重绘为一个精致、干净、层次分明的原生 SVG 矢量图（透明背景，绝不画整画布底色矩形）。

硬性要求：
1. 只输出纯 JSON 对象：{"title": "简短中文名称", "svg": "<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 512 512\\" width=\\"512\\" height=\\"512\\">...</svg>"}。
2. 高度还原输入图片的主体轮廓、姿态朝向、比例、配色、光影渐变、发型、五官表情与服装/纹理细节；背景完全透明（禁止全画布 <rect> 背景）。
3. 必须按动画友好语义将图形分组到顶层 `<g id="...">`（按从后到前的正确遮挡顺序排列）：
   - 人物（kind=human）优先使用标准分件 ID：`back-hair`、`legs`、`shoes`、`torso`、`left-arm`、`right-arm`、`face`、`ears`、`eyebrows`、`eyes`、`mouth`、`front-hair`（若为侧面则用 `far-arm`/`near-arm` 替代左右臂；确保 `eyes` 独立成组且不被 `front-hair` 遮住）。
   - 动物（kind=animal）使用语义 ID：`tail`、`legs`、`body`、`head`、`ears`、`eyes`、`mouth`。
   - 器物（kind=object）使用语义 ID：如 `body`、`handle`、`rim`、`details`、`highlight`。
   - 多物品场景（kind=multi-object）：**务必把画面中的每一个独立物品/元素分别放进各自的顶层 `<g id="obj-...">`**（如 `obj-cup`、`obj-lamp`、`obj-plant`、`obj-book`、`obj-cloud`、`obj-sun`），按从后到前的正确遮挡顺序排列；若有桌面/底座/地面元素请单独放进 `<g id="bg-surface">`。被前方物体轻微遮挡的后方物体请补全完整轮廓，避免移动时出现缺口。
4. 禁止任何 `<g>` 或 `<path>` 的 `id` 与 `<defs>` 里的 gradient/clipPath `id` 同名（`<defs>` 的 gradient ID 请统一加 `grad-` 前缀）。
5. 使用 25~90 个干净平滑的矢量图形（path / circle / ellipse / rect / polygon），善用 `<defs>` 线性/径向渐变和柔和描边提升精致度。
6. 严禁外部链接、严禁 `<image>`、严禁 `<script>`、严禁 `<foreignObject>`，确保 XML 语法 100% 合法。"""


def image_to_svg_with_gpt(
    image_path: Path,
    *,
    kind: str = "human",
) -> tuple[bytes, dict, dict]:
    """Convert an uploaded image into a cleanly layered native SVG using openai/gpt-6.3-astra."""
    import base64
    import io

    token = os.environ.get(KEY_ENV, "").strip()
    if not token or not re.fullmatch(r"[!-~]+", token) or '"' in token or "\\" in token:
        raise RuntimeError(f"缺少有效的 {KEY_ENV}，无法调用 GPT-6.3 看图转 SVG。")

    with Image.open(image_path) as im:
        img = im.convert("RGBA")
        max_side = 768
        if max(img.size) > max_side:
            scale = max_side / max(img.size)
            img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.Resampling.LANCZOS)
        # Composite onto white for clean vision reading if transparent
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        rgb = bg.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    kind_norm = str(kind or "human").strip().lower()
    user_text = (
        f"请将这张图片中的主体（类型：{kind_norm}）高保真转换为干净分层的 512×512 透明底 SVG 矢量图。"
        "保留原图的比例、配色、姿态和五官/外观特征，按系统提示的语义 `<g id=...>` 分好图层，仅返回 JSON。"
    )
    if kind_norm == "multi-object":
        user_text += "使用统一画布，保留全部物品及相对位置。每件物品的配饰与主体放在同一个完整组内，不得横切。复杂场景可突破90个图形上限，用 defs 与 use 复用局部细节，确保完整闭合。"
    timeout = 900 if kind_norm == "multi-object" else 240
    body_dict = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": IMAGE_TO_SVG_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            },
        ],
        "stream": False,
        "max_tokens": 40000 if kind_norm == "multi-object" else 16000,
        "response_format": {"type": "json_object"},
        "temperature": 0.25,
    }
    body_str = json.dumps(body_dict, ensure_ascii=False)
    t0 = time.perf_counter()
    payload = post_studio_json(body_str, token, timeout)
    elapsed = round(time.perf_counter() - t0, 3)
    actual = payload.get("model")
    if not isinstance(actual, str) or not re.fullmatch(re.escape(MODEL) + r"(?:-\d{4,8})?", actual, re.I):
        raise RuntimeError(f"返回模型不符（期望 {MODEL}，实际 {actual}），已停止。")
    choice = payload["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError(f"GPT-6.3 看图转 SVG 输出未完整结束 ({choice.get('finish_reason')})")

    raw_text = (choice["message"].get("content") or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text)
    parsed = json.loads(cleaned)
    svg_str = str(parsed.get("svg") or "").strip()
    if "<svg" not in svg_str.lower() or "</svg>" not in svg_str.lower():
        raise ValueError("GPT-6.3 未返回有效的 <svg> 文档")
    if re.search(r"<(?:script|foreignObject|image)\b", svg_str, re.I):
        raise ValueError("生成的 SVG 包含不允许的标签")
    non_ns_svg = re.sub(r'xmlns(?::\w+)?="https?://www\.w3\.org/[^"]*"', "", svg_str, flags=re.I)
    if re.search(r"https?://", non_ns_svg, re.I):
        raise ValueError("生成的 SVG 包含不允许的外链")

    svg_bytes = svg_str.encode("utf-8")
    ET.fromstring(svg_bytes)
    try:
        from .svg_cleanup import _deduplicate_svg_paint_ids, _strip_backdrop_and_tighten_viewbox
        svg_bytes = _deduplicate_svg_paint_ids(svg_bytes)
        svg_bytes, strip_info = _strip_backdrop_and_tighten_viewbox(svg_bytes)
    except Exception:
        strip_info = {"removed_backdrop_elements": 0}
    probe = raster(svg_bytes, 256, 256)
    if probe.getchannel("A").getbbox() is None:
        raise ValueError("GPT-6.3 看图生成的 SVG 渲染为空白")

    meta = {
        "backend": PROVIDER.lower(),
        "model": actual,
        "source": "gpt-6.3-image-to-svg",
        "title": str(parsed.get("title") or "").strip(),
        "inference_seconds": elapsed,
        "svg_sha256": _digest(svg_bytes),
        "removed_backdrop_elements": strip_info.get("removed_backdrop_elements", 0),
    }
    route = {
        "stage": "image-to-svg",
        "provider": PROVIDER, "requested": MODEL,
        "actual": actual,
        "elapsed_seconds": elapsed,
        "request_sha256": _digest(body_str.encode("utf-8")),
        "response_sha256": _digest(raw_text.encode("utf-8")),
        "completion_tokens": (payload.get("usage") or {}).get("completion_tokens"),
    }
    return svg_bytes, meta, route


def _detect_object_tiles(image_path: Path, max_tiles: int = 4, *, isolated=False) -> tuple[tuple[int, int], list[tuple[int, int, int, int, str]]]:
    """Detect separate objects via connected components, keeping dense scenes intact."""
    import numpy as np

    with Image.open(image_path) as im:
        rgba = im.convert("RGBA")
        W, H = rgba.size
        scale = min(1.0, (640.0 if isolated else 160.0) / max(W, H))
        sw, sh = max(16, round(W * scale)), max(16, round(H * scale))
        small = rgba.resize((sw, sh), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.int16)

    alpha = arr[:, :, 3]
    border_alpha = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
    if float(np.mean(border_alpha < 24)) > 0.08:
        fg = alpha >= 24
    else:
        corners = np.array([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]], dtype=np.int16)
        bg_rgb = np.median(corners, axis=0)
        diff = np.max(np.abs(arr[:, :, :3] - bg_rgb[None, None, :]), axis=2)
        fg = diff > 20

    # Connected components on downsampled foreground mask
    visited = np.zeros((sh, sw), dtype=bool)
    comps: list[tuple[int, int, int, int, int]] = []
    min_area = max(12, int(sw * sh * (0.001 if isolated else 0.012)))
    for y in range(sh):
        for x in range(sw):
            if not fg[y, x] or visited[y, x]:
                continue
            stack = [(x, y)]
            visited[y, x] = True
            x0 = x1 = x
            y0 = y1 = y
            area = 0
            while stack:
                cx, cy = stack.pop()
                area += 1
                if cx < x0: x0 = cx
                if cx > x1: x1 = cx
                if cy < y0: y0 = cy
                if cy > y1: y1 = cy
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < sw and 0 <= ny < sh and fg[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((nx, ny))
            if area >= min_area:
                comps.append((x0, y0, x1 + 1, y1 + 1, area))

    debris = int(fg.sum()) - sum(c[4] for c in comps)
    tolerance = min(min_area, int(fg.sum() * 0.01)) if isolated else 0
    if 2 <= len(comps) <= max_tiles and debris <= tolerance:
        if isolated:
            # Shrink padding to the nearest separating gap, never crop a neighbour.
            gaps = [max(a[0]-b[2], b[0]-a[2], a[1]-b[3], b[1]-a[3])
                    for i, a in enumerate(comps) for b in comps[:i]]
            if min(gaps) < 1:
                return (W, H), [(0, 0, W, H, "scene")]
            limit = math.floor(min(gaps) / scale / 2)
        comps.sort(key=lambda c: (c[1] // max(1, sh // 4), c[0]))
        tiles = []
        for idx, (x0, y0, x1, y1, _) in enumerate(comps):
            pad_x = max(4, round((x1 - x0) / scale * 0.04))
            pad_y = max(4, round((y1 - y0) / scale * 0.04))
            if isolated:
                pad_x, pad_y = min(limit, pad_x), min(limit, pad_y)
            rx0 = max(0, round(x0 / scale) - pad_x)
            ry0 = max(0, round(y0 / scale) - pad_y)
            rx1 = min(W, round(x1 / scale) + pad_x)
            ry1 = min(H, round(y1 / scale) + pad_y)
            if any(rx0 < right and left < rx1 and ry0 < bottom and top < ry1
                   for left, top, right, bottom, _ in tiles):
                return (W, H), [(0, 0, W, H, "scene")]
            tiles.append((rx0, ry0, rx1, ry1, f"obj-{idx + 1}"))
        return (W, H), tiles

    # A low gradient can run right through a face. Never cut a connected scene.
    return (W, H), [(0, 0, W, H, "scene")]


def _namespace_and_extract_tile_svg(
    svg_bytes: bytes,
    prefix: str,
    dest_box: tuple[int, int, int, int],
    tile_label: str,
    *, strip_background=False,
) -> tuple[str, list[str]]:
    """Namespace all IDs in a tile SVG and position its content at dest_box=(x0,y0,x1,y1)."""
    text = svg_bytes.decode("utf-8", errors="replace").strip()
    text = re.sub(r"<\?xml[^?]*\?>", "", text).strip()
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text, flags=re.I).strip()
    root = ET.fromstring(text)
    vx, vy, vw, vh = _parse_viewbox(root)

    from .svg_cleanup import _deduplicate_svg_paint_ids

    _deduplicate_svg_paint_ids(root)
    if strip_background:
        from .svg_cleanup import (_is_backdrop_shape, _parse_hex_or_rgb,
                               _strip_bg_groups, _strip_leading_backdrops)
        # A generated paper gradient can sit alongside real sticker strokes.
        # Only normalize canvas-sized paths in a declared background group.
        paper = set()
        for gradient in root.iter():
            if gradient.tag.rsplit("}", 1)[-1] not in {"linearGradient", "radialGradient"}:
                continue
            stops = [_parse_hex_or_rgb(stop.get("stop-color")) for stop in gradient]
            if stops and all(c and min(c) >= 235 and max(c)-min(c) <= 18 for c in stops):
                paper.add(f'url(#{gradient.get("id")})')
        for group in root:
            if group.get("id", "").lower() not in {"background", "bg"}:
                continue
            for shape in list(group):
                if shape.get("fill") in paper:
                    probe = copy.copy(shape)
                    probe.set("fill", "#ffffff")
                    if _is_backdrop_shape(probe, vw, vh, min_w=.99, min_h=.99):
                        group.remove(shape)
        _strip_bg_groups(root, vw, vh)
        _strip_leading_backdrops(root, vw, vh)
    ids = {el.get("id"): prefix + el.get("id") for el in root.iter() if el.get("id")}
    for el in root.iter():
        for key, value in list(el.attrib.items()):
            if key == "id" and value in ids:
                el.set(key, ids[value])
            elif key.rsplit("}", 1)[-1] == "href" and value.startswith("#") and value[1:] in ids:
                el.set(key, "#" + ids[value[1:]])
            elif "url(" in value:
                el.set(key, re.sub(r"url\(#([^)]+)\)", lambda m: "url(#" + ids[m[1]] + ")" if m[1] in ids else m[0], value))

    defs_chunks, body = [], []
    for child in root:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "defs":
            defs_chunks.append(ET.tostring(child, encoding="unicode"))
        elif (not body and tag == "rect" and child.get("fill", "").lower() in {"white", "#fff", "#ffffff"}
              and child.get("width") in {"100%", f"{vw:g}"} and child.get("height") in {"100%", f"{vh:g}"}):
            continue
        else:
            body.append(child)

    x0, y0, x1, y1 = dest_box
    tw, th = max(1.0, float(x1 - x0)), max(1.0, float(y1 - y0))
    # A square model canvas can contain a letterboxed strip. Map its ink, not its padding.
    if max(tw / th, th / tw) > 2 and abs(vw - vh) < 0.01:
        bounds = raster(svg_bytes, 1024, 1024).getchannel("A").getbbox()
        if bounds:
            left, top, right, bottom = bounds
            ratio = (right - left) / (bottom - top)
            if abs(math.log(ratio * th / tw)) < 0.4:
                vx, vy = vx + left * vw / 1024, vy + top * vh / 1024
                vw, vh = (right - left) * vw / 1024, (bottom - top) * vh / 1024
    sx, sy = tw / max(1.0, vw), th / max(1.0, vh)
    tf = f"translate({x0:.2f},{y0:.2f}) scale({sx:.5f},{sy:.5f}) translate({-vx:.2f},{-vy:.2f})"

    objects = [el for el in body if el.tag.rsplit("}", 1)[-1] == "g" and el.get("id", "").startswith(prefix + "obj-")]
    groups_out = []
    batches = [[el] for el in body] if len(objects) >= 2 else [body]
    for index, batch in enumerate(batches):
        gid = tile_label
        if len(objects) >= 2:
            gid = batch[0].attrib.pop("id", f"{prefix}item-{index}")
        wrapper = ET.Element("g", id=gid, transform=tf)
        wrapper.extend(batch)
        groups_out.append(ET.tostring(wrapper, encoding="unicode"))

    return "\n".join(defs_chunks), groups_out


_tile_lock = threading.Lock()
_next_tile_start = 0.0


def _trace_qianfan_tile(trace, path, cfg):
    """Space starts across Studio jobs and share one cooldown after RPM errors."""
    global _next_tile_start
    interval = 60 / max(1, int(os.getenv("UM_QIANFAN_TILE_RPM", "4")))
    for attempt in range(3):
        while True:
            with _tile_lock:
                now = time.monotonic()
                delay = _next_tile_start - now
                if delay <= 0:
                    _next_tile_start = now + interval
                    break
            time.sleep(delay)
        try:
            return trace(path, cfg)
        except RuntimeError as exc:
            if "HTTP 429" not in str(exc) or "rpm_rate_limit_exceeded" not in str(exc):
                raise
            with _tile_lock:
                _next_tile_start = max(_next_tile_start, time.monotonic() + 60)
            if attempt == 2:
                raise


def image_to_svg_tiled(
    image_path: Path,
    *,
    engine: str = "qianfan",
    kind: str = "multi-object",
    max_tiles: int = 4,
    per_object: bool = False,
    progress=None,
) -> tuple[bytes, dict]:
    """Vectorize crops and stitch them in source coordinates. Studio requires isolated objects."""
    from . import api as um_api
    if engine not in ("qianfan", "mlx-q8", "gpt-6.3"):
        raise ValueError("未知 SVG 转换引擎")

    t0 = time.perf_counter()
    (W, H), tiles = _detect_object_tiles(image_path, max_tiles=max_tiles, isolated=per_object)
    report = progress or (lambda _: None)
    labels = None
    guides = None
    segmentation = "components"
    if per_object and len(tiles) < 2:
        from .sheet_masks import automatic_guides, local_guides, split_sheet
        guides = local_guides(image_path, report)
        segmentation = "guided-seams" if guides else "automatic-seams"

    with Image.open(image_path) as im:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        rgb = bg.convert("RGB")

        if segmentation == "automatic-seams":
            report("自动识别粘连物品的行列与轮廓")
            guides = automatic_guides(rgb, max_tiles)
            if guides is None:
                raise ValueError("未能可靠分离多个物品，已停止整图转换。请将物品分开或导入分层 SVG。")
            write_json(image_path.parent / "automatic-seams.json", guides)
        if guides is not None:
            tiles, labels = split_sheet(rgb, guides, max_tiles)
            labels.save(image_path.parent / "regions.png")
        if per_object:
            report(f"已分离 {len(tiles)} 个物品，开始逐个转换 SVG")
        with tempfile.TemporaryDirectory() as scratch:
            tile_paths: list[tuple[int, tuple[int, int, int, int, str], Path]] = []
            for idx, box in enumerate(tiles):
                x0, y0, x1, y1, label = box
                crop = rgb.crop((x0, y0, x1, y1))
                if labels is not None:
                    outside = labels.crop(box[:4]).point(lambda v: 0 if v == idx+1 else 255)
                    crop.paste("white", mask=outside)
                tp = Path(scratch) / f"tile-{idx}.png"
                crop.save(tp, "PNG")
                tile_paths.append((idx, box, tp))

            local_receipts = []

            def _trace_one(item):
                idx, box, tp = item
                if per_object:
                    report(f"转换 SVG · 物品 {idx + 1}/{len(tiles)}")
                if engine == "mlx-q8":
                    from .backend import trace
                    raw_svg, receipt = trace(tp, engine)
                    local_receipts.append(dict(tile=idx, **receipt))
                elif engine == "gpt-6.3":
                    raw_svg, _, _ = image_to_svg_with_gpt(tp, kind="object" if per_object else kind)
                else:
                    cfg = um_api.Config.for_qianfan()
                    try:
                        raw_svg = _trace_qianfan_tile(um_api.trace, tp, cfg)
                    except ValueError as exc:
                        if not per_object or "complete self-contained SVG" not in str(exc):
                            raise
                        report(f"物品 {idx + 1}/{len(tiles)} 返回不完整，仅重试该物品")
                        with Image.open(tp) as image:
                            side = max(1, min(768, max(image.size) // 2))
                            image.thumbnail((side, side), Image.Resampling.LANCZOS)
                            retry = tp.with_suffix(".retry.png")
                            image.save(retry)
                        try:
                            raw_svg = _trace_qianfan_tile(um_api.trace, retry, cfg)
                        except ValueError as err:
                            raise ValueError(f"物品 {idx + 1}/{len(tiles)} 重试失败：{err}") from err
                if labels is not None:
                    (image_path.parent / f"item-{idx+1:02}.svg").write_bytes(raw_svg)
                return idx, box, raw_svg

            if per_object:
                results = [_trace_one(item) for item in tile_paths]
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(tile_paths))) as pool:
                    results = list(pool.map(_trace_one, tile_paths))

    composite = stitch_tiles(results, W, H, per_object)
    elapsed = round(time.perf_counter() - t0, 3)
    meta = {
        "backend": PROVIDER.lower() if engine == "gpt-6.3" else engine,
        "model": MODEL if engine == "gpt-6.3" else um_api.QIANFAN_MODEL,
        "source": f"tiled-{engine}-svg",
        "tiles": len(tiles),
        "segmentation": segmentation,
        "boxes": tiles,
        "inference_seconds": elapsed,
        "svg_sha256": _digest(composite),
    }
    if engine == "mlx-q8":
        from .metal import REPO
        meta.update(model=REPO, receipts=sorted(local_receipts, key=lambda r: r["tile"]))
    return composite, meta


def stitch_tiles(results, W, H, per_object):
    """Assemble independent traces without changing their source coordinates."""
    results.sort(key=lambda r: r[0])
    all_defs: list[str] = []
    all_groups: list[str] = []
    for idx, (x0, y0, x1, y1, label), raw_svg in results:
        defs_str, grp_list = _namespace_and_extract_tile_svg(
            raw_svg, f"t{idx}-", (x0, y0, x1, y1), label, strip_background=per_object,
        )
        if defs_str.strip():
            all_defs.append(defs_str)
        if per_object and len(grp_list) > 1:
            all_groups.append(f'<g id="{label}">' + "".join(grp_list) + "</g>")
        else:
            all_groups.extend(grp_list)

    defs_block = f"<defs>\n{''.join(all_defs)}\n</defs>" if all_defs else ""
    composite = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f"{defs_block}\n"
        + "\n".join(all_groups)
        + "\n</svg>"
    ).encode("utf-8")

    # Validate XML & rasterize check
    ET.fromstring(composite)
    probe = raster(composite, 256, 256)
    if probe.getchannel("A").getbbox() is None:
        raise ValueError("分块拼接生成的 SVG 渲染为空白")

    return composite


DEFAULT_MULTI_OBJECT_MOTION_PROMPT = "画面中的每个物品按错落节奏依次灵动起来：站立物品轻快弹跳或摇摆，悬浮元素柔和漂浮旋转，镜头微幅推近并伴随细腻星光。确保浅肤色与背景有明显对比，避免脸部和背景融为一体。需要在小屏幕也能辨认各个玩偶各自的动作，避免整组平移。"

MULTI_OBJECT_MOTION_SYSTEM_PROMPT = """你是顶级 2D 多物品原生 SVG 场景动效导演（Multi-Object SVG Scene Choreographer）。
你会收到一个包含多个独立物品 `<g id="...">` 图层的 SVG 场景摘要（viewBox、主色调、以及每个物品的 `id`、包围盒 `bbox: [x0, y0, x1, y1]` 和中心 `center: [cx, cy]`）和用户的动效要求。

请只输出一个合法 JSON 对象（不要 markdown 代码块，不要解释文字），结构如下：
{
  "title": "简短中文动效标题",
  "mood": "joyful | calm | energetic | dreamy | cool",
  "background": {"top": "#hex", "bottom": "#hex", "accent": "#hex"},
  "camera": {
    "zoom": [[0.0, 1.0], [0.5, 1.04], [1.0, 1.0]],
    "pan_x": [[0.0, 0.0], [1.0, 0.0]],
    "pan_y": [[0.0, 0.0], [1.0, 0.0]],
    "tilt_deg": [[0.0, 0.0], [1.0, 0.0]]
  },
  "actor": {
    "pivot": [0.5, 0.92],
    "translate_x": [[0.0, 0.0], [1.0, 0.0]],
    "translate_y": [[0.0, 0.0], [1.0, 0.0]],
    "scale_x": [[0.0, 1.0], [1.0, 1.0]],
    "scale_y": [[0.0, 1.0], [1.0, 1.0]],
    "rotate_deg": [[0.0, 0.0], [1.0, 0.0]],
    "breathe_amp": 0.0,
    "breathe_hz": 0.5,
    "sway_deg": 0.0,
    "sway_hz": 0.4
  },
  "layer_motions": [
    {
      "id": "obj-cup",
      "pivot": [180.0, 360.0],
      "translate_y": [[0.0, 0.0], [0.18, 0.0], [0.28, -22.0], [0.40, 0.0], [1.0, 0.0]],
      "rotate_deg": [[0.0, 0.0], [0.24, -6.0], [0.36, 4.0], [0.46, 0.0], [1.0, 0.0]],
      "scale_x": [[0.0, 1.0], [0.18, 1.06], [0.28, 0.96], [0.40, 1.05], [0.48, 1.0], [1.0, 1.0]],
      "scale_y": [[0.0, 1.0], [0.18, 0.94], [0.28, 1.05], [0.40, 0.95], [0.48, 1.0], [1.0, 1.0]]
    }
  ],
  "ground_shadow": {"enabled": true, "color": "#262320", "opacity": 0.14},
  "fx": [
    {"type": "sparkles | stars | floating_dots | halo | rings | hearts | confetti", "count": 8, "colors": ["#fbbf24", "#38bdf8"], "start_frac": 0.05, "end_frac": 0.95, "speed": 0.9, "size": 0.9}
  ]
}

关键编排原则（务必严格遵守）：
1. **保持整图 `actor` 静止**（`translate=0, scale=1, rotate=0`），把全部表演放在 `layer_motions` 里，让每个物品拥有自己独立的生命力！
2. **错落节奏（Staggered Timing）**：不要让所有物品同时做完全一样的动作！给不同物品安排错开的起跳/摇摆/悬浮节拍（例如物品 A 在 0.15~0.45 弹跳，物品 B 在 0.35~0.70 摇摆，物品 C 全程轻柔漂浮）。
3. **枢轴 `pivot` 必须符合物理重心**：
   - 摆放在桌面/地面的物体（杯子、台灯、盆栽、书本等）用底边中心 `[cx, y1]` 作为 `pivot`，这样弹跳和左右摇摆稳稳踩在支撑面上；
   - 空中/悬浮元素（云朵、太阳、热气、星星、图标等）用中心 `[cx, cy]` 作为 `pivot`。
   - 桌面/地面支撑层（如 `bg-surface`、`table`、`desk`、`floor`）保持静止，不要放进 `layer_motions`。
4. **动作克制自然、首尾平滑循环**：每个 `id` 必须严格来自输入 `layers` 列表；`translate_x/y` 单位为 viewBox 像素，幅度自然不飞出画外；所有关键帧时间 0.0~1.0 单调递增，首尾平滑归零。
5. `fx` 最多 2 组，点缀氛围即可。"""


def direct_multi_object_motion_with_gpt(
    svg_bytes: bytes,
    prompt: str,
    *,
    duration: float = 5.0,
    aspect: str = "9:16",
    bg_style: str = "studio",
    analysis: dict | None = None,
) -> tuple[dict, dict]:
    """Call openai/gpt-6.3-astra to choreograph independent per-object SVG layer motion."""
    token = os.environ.get(KEY_ENV, "").strip()
    if not token or not re.fullmatch(r"[!-~]+", token) or '"' in token or "\\" in token:
        raise RuntimeError(f"缺少有效的 {KEY_ENV}，无法调用 GPT-6.3 编排多物品动效。")

    summary = summarize_svg_for_director(svg_bytes, analysis=analysis)
    w, h = ASPECT_SIZES.get(aspect, (540, 960))
    director_summary = {
        "viewBox": summary["viewBox"],
        "aspect": summary["aspect"],
        "path_count": summary["path_count"],
        "palette": summary["palette"],
        "layers": summary.get("layers") or [],
    }
    user_payload = {
        "recognition": analysis,
        "motion_prompt": (prompt or "").strip() or DEFAULT_MULTI_OBJECT_MOTION_PROMPT,
        "kind": "multi-object",
        "duration_sec": round(float(duration), 2),
        "canvas": {"width": w, "height": h, "aspect": aspect},
        "bg_style": bg_style,
        "svg_summary": director_summary,
    }
    if len(director_summary["layers"]) > 8:
        user_payload["output_constraints"] = (
            "本镜图层密集。对每个可动物品分别输出且只输出一次 id 及必要的轨道。"
            "静止属性省略，使用默认值。每条轨道最多六个关键点，动作错开，"
            "位移须受相邻物品间距约束，避免遮挡。确保所有物品参与。")
    body_dict = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": MULTI_OBJECT_MOTION_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "stream": False,
        "max_tokens": 16000,
        "response_format": {"type": "json_object"},
        "temperature": 0.3,
    }
    body_str = json.dumps(body_dict, ensure_ascii=False)
    t0 = time.perf_counter()
    payload = post_studio_json(body_str, token, 300)
    elapsed = round(time.perf_counter() - t0, 3)
    actual = payload.get("model")
    if not isinstance(actual, str) or not re.fullmatch(re.escape(MODEL) + r"(?:-\d{4,8})?", actual, re.I):
        raise RuntimeError(f"返回模型不符（期望 {MODEL}，实际 {actual}），已停止。")
    choice = payload["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError(f"GPT-6.3 输出未完整结束 ({choice.get('finish_reason')})")

    raw_text = (choice["message"].get("content") or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text)
    parsed = json.loads(cleaned)
    # Strip part_motions if any so validate_motion_plan keeps per-object layer_motions active
    if isinstance(parsed, dict):
        parsed.pop("part_motions", None)
    plan = validate_motion_plan(parsed, bg_style=bg_style, svg_summary=summary, allow_object_dynamics=False)
    plan["planner"] = actual
    plan["motion_prompt"] = user_payload["motion_prompt"]

    route = {
        "stage": "multi-object-motion-director",
        "provider": PROVIDER, "requested": MODEL,
        "actual": actual,
        "elapsed_seconds": elapsed,
        "request_sha256": _digest(body_str.encode("utf-8")),
        "response_sha256": _digest(raw_text.encode("utf-8")),
        "completion_tokens": (payload.get("usage") or {}).get("completion_tokens"),
    }
    return plan, route


def direct_object_motion_with_gpt(
    svg_bytes: bytes,
    prompt: str,
    *,
    duration: float = 5.0,
    aspect: str = "1:1",
    bg_style: str = "studio",
    analysis: dict | None = None,
) -> tuple[dict, dict]:
    """Call openai/gpt-6.3-astra to choreograph object/product SVG Motion."""
    token = os.environ.get(KEY_ENV, "").strip()
    if not token or not re.fullmatch(r"[!-~]+", token) or '"' in token or "\\" in token:
        raise RuntimeError(f"缺少有效的 {KEY_ENV}，无法调用 GPT-6.3 编排物品动效。")

    summary = summarize_svg_for_director(svg_bytes, analysis=analysis)
    w, h = ASPECT_SIZES.get(aspect, (720, 720))
    user_payload = {
        "recognition": analysis,
        "motion_prompt": (prompt or "").strip() or DEFAULT_OBJECT_MOTION_PROMPT,
        "kind": "object",
        "duration_sec": round(float(duration), 2),
        "canvas": {"width": w, "height": h, "aspect": aspect},
        "bg_style": bg_style,
        "svg_summary": summary,
    }
    body_dict = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": OBJECT_MOTION_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "stream": False,
        "max_tokens": 12000,
        "response_format": {"type": "json_object"},
        "temperature": 0.3,
    }
    body_str = json.dumps(body_dict, ensure_ascii=False)
    t0 = time.perf_counter()
    payload = post_studio_json(body_str, token, 120)
    elapsed = round(time.perf_counter() - t0, 3)
    actual = payload.get("model")
    if not isinstance(actual, str) or not re.fullmatch(re.escape(MODEL) + r"(?:-\d{4,8})?", actual, re.I):
        raise RuntimeError(f"返回模型不符（期望 {MODEL}，实际 {actual}），已停止。")
    choice = payload["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError(f"GPT-6.3 输出未完整结束 ({choice.get('finish_reason')})")

    raw_text = (choice["message"].get("content") or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text)
    parsed = json.loads(cleaned)
    plan = validate_motion_plan(parsed, bg_style=bg_style, svg_summary=summary, allow_object_dynamics=True)
    plan["planner"] = actual
    plan["motion_prompt"] = user_payload["motion_prompt"]

    route = {
        "stage": "object-motion-director",
        "provider": PROVIDER, "requested": MODEL,
        "actual": actual,
        "elapsed_seconds": elapsed,
        "request_sha256": _digest(body_str.encode("utf-8")),
        "response_sha256": _digest(raw_text.encode("utf-8")),
        "completion_tokens": (payload.get("usage") or {}).get("completion_tokens"),
    }
    return plan, route


def _ease_in_out(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def _eval_track(track: list[list[float]], frac: float) -> float:
    if not track:
        return 0.0
    if frac <= track[0][0]:
        return track[0][1]
    if frac >= track[-1][0]:
        return track[-1][1]
    for i in range(len(track) - 1):
        t0, v0 = track[i]
        t1, v1 = track[i + 1]
        if t0 <= frac <= t1:
            span = max(1e-6, t1 - t0)
            u = _ease_in_out((frac - t0) / span)
            return v0 + (v1 - v0) * u
    return track[-1][1]


def _extract_svg_inner(svg_bytes: bytes) -> tuple[str, tuple[float, float, float, float]]:
    """Strip outer <svg> wrapper cleanly and return (inner_xml, viewBox)."""
    text = svg_bytes.decode("utf-8", errors="replace").strip()
    text = re.sub(r"<\?xml[^?]*\?>", "", text).strip()
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text, flags=re.I).strip()
    root = ET.fromstring(text)
    vb = _parse_viewbox(root)
    m_open = re.search(r"<svg\b[^>]*>", text, flags=re.I | re.S)
    m_close = re.search(r"</svg>\s*$", text, flags=re.I)
    if not m_open or not m_close:
        raise ValueError("Invalid SVG document")
    inner = text[m_open.end():m_close.start()]
    return inner, vb


def _render_fx_svg(fx_list: list[dict], frac: float, t: float, w: int, h: int, cx: float, cy: float, actor_h: float) -> str:
    parts = []
    for fidx, fx in enumerate(fx_list):
        s_f = fx["start_frac"]
        e_f = fx["end_frac"]
        if frac < s_f or frac > e_f:
            continue
        local_f = (frac - s_f) / max(1e-4, e_f - s_f)
        env = min(1.0, local_f / 0.12) * min(1.0, (1.0 - local_f) / 0.12)
        ftype = fx["type"]
        count = fx["count"]
        colors = fx["colors"]
        spd = fx["speed"]
        sz = fx["size"]

        if ftype == "halo":
            pulse = 1.0 + 0.08 * math.sin(2.0 * math.pi * t * 0.8 * spd + fidx)
            r = actor_h * 0.42 * sz * pulse
            col = colors[0]
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy - actor_h * 0.48:.1f}" r="{r:.1f}" '
                f'fill="none" stroke="{col}" stroke-width="{3.0 * sz:.1f}" '
                f'opacity="{0.28 * env:.3f}" stroke-dasharray="10 8"/>'
            )
            continue

        if ftype == "rings":
            for i in range(min(count, 4)):
                phase = (t * 0.45 * spd + i / max(1, min(count, 4))) % 1.0
                r = actor_h * (0.18 + 0.48 * phase) * sz
                op = (1.0 - phase) * 0.35 * env
                col = colors[i % len(colors)]
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy - actor_h * 0.45:.1f}" r="{r:.1f}" '
                    f'fill="none" stroke="{col}" stroke-width="{2.5 * sz:.1f}" opacity="{op:.3f}"/>'
                )
            continue

        for i in range(count):
            seed = (fidx + 1) * 97 + i * 31
            angle_base = (seed % 360) * math.pi / 180.0
            radius_frac = 0.32 + ((seed * 17) % 100) / 100.0 * 0.34
            # Keep particles around the perimeter of the character, not blocking the face
            px = cx + math.cos(angle_base + t * 0.25 * spd) * (actor_h * radius_frac * 0.92)
            drift = ((t * 0.22 * spd + (i / max(1, count))) % 1.0)
            if ftype == "confetti":
                py = (cy - actor_h * 0.95) + drift * (actor_h * 1.15)
                px += math.sin(t * 3.0 * spd + seed) * 14.0
                op = math.sin(math.pi * drift) * 0.85 * env
            else:
                py = (cy - actor_h * 0.10) - drift * (actor_h * 0.95)
                op = math.sin(math.pi * drift) * 0.85 * env
            col = colors[i % len(colors)]
            twinkle = 0.65 + 0.35 * math.sin(2.0 * math.pi * (t * 1.4 * spd + i * 0.37))
            r = (4.5 + (seed % 5)) * sz * twinkle
            if op <= 0.02:
                continue
            if ftype in ("sparkles", "stars"):
                rot = (t * 45.0 * spd + seed) % 360.0
                d = (
                    f"M 0 {-r*1.5:.1f} Q 0 0 {r*1.5:.1f} 0 "
                    f"Q 0 0 0 {r*1.5:.1f} Q 0 0 {-r*1.5:.1f} 0 Q 0 0 0 {-r*1.5:.1f} Z"
                )
                parts.append(
                    f'<path d="{d}" fill="{col}" opacity="{op:.3f}" '
                    f'transform="translate({px:.1f},{py:.1f}) rotate({rot:.1f})"/>'
                )
            elif ftype == "hearts":
                s = r * 0.14
                parts.append(
                    f'<path d="M 0 3 C -6 -3 -10 2 -10 6 C -10 11 0 16 0 18 C 0 16 10 11 10 6 C 10 2 6 -3 0 3 Z" '
                    f'fill="{col}" opacity="{op:.3f}" '
                    f'transform="translate({px:.1f},{py:.1f}) scale({s:.3f})"/>'
                )
            elif ftype == "confetti":
                rot = (t * 120.0 * spd + seed) % 360.0
                rw, rh = r * 1.4, r * 0.7
                parts.append(
                    f'<rect x="{-rw/2:.1f}" y="{-rh/2:.1f}" width="{rw:.1f}" height="{rh:.1f}" rx="1.5" '
                    f'fill="{col}" opacity="{op:.3f}" '
                    f'transform="translate({px:.1f},{py:.1f}) rotate({rot:.1f})"/>'
                )
            else:
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r*0.7:.1f}" fill="{col}" opacity="{op:.3f}"/>'
                )
    return "\n".join(parts)


def build_frame_svg(
    inner_svg: str,
    vb: tuple[float, float, float, float],
    plan: dict,
    *,
    frame_idx: int,
    total_frames: int,
    fps: int,
    width: int,
    height: int,
    bg_style: str = "studio",
    transparent: bool = False,
) -> bytes:
    """Compose a single crisp native SVG frame from the GPT-6.3 choreography plan."""
    frac = frame_idx / max(1, total_frames - 1)
    t = frame_idx / max(1, fps)

    vx, vy, vw, vh = vb
    # Target actor height on stage (~56% of canvas height, capped by 72% of width)
    max_h = height * 0.58
    max_w = width * 0.72
    base_scale = min(max_h / max(1.0, vh), max_w / max(1.0, vw))
    actor_w = vw * base_scale
    actor_h = vh * base_scale

    cx = width * 0.5
    ground_y = height * 0.78
    crop = plan.get("framing")
    if crop:
        base_scale = height * (.78 if crop["kind"] == "bust" else .94) / (vh * max(.2, crop["bottom"]-crop["top"]))
        # Leave room for the shoulder line and the widest lateral hair swing in portrait video.
        if crop["kind"] == "bust":
            base_scale = min(base_scale, width*.84/vw)
        actor_w, actor_h = vw*base_scale, vh*base_scale
        cx += (.5-crop["center"]) * actor_w
        if crop["kind"] == "bust":
            visible = actor_h*(crop["bottom"]-crop["top"])
            ground_y = min(.958*height, .23*height+visible) + (1-crop["bottom"])*actor_h
        else:
            ground_y = 1.12*height + (1-crop["bottom"])*actor_h

    # Camera evaluation
    cam = plan["camera"]
    cam_zoom = _eval_track(cam["zoom"], frac)
    cam_px = _eval_track(cam["pan_x"], frac) * width
    cam_py = _eval_track(cam["pan_y"], frac) * height
    cam_tilt = _eval_track(cam["tilt_deg"], frac)

    # Actor evaluation (Disney squash & stretch + continuous breathe/sway)
    act = plan["actor"]
    piv_x_frac, piv_y_frac = act["pivot"]
    tx = _eval_track(act["translate_x"], frac) * actor_h
    ty = _eval_track(act["translate_y"], frac) * actor_h
    sx = _eval_track(act["scale_x"], frac)
    sy = _eval_track(act["scale_y"], frac)
    rot = _eval_track(act["rotate_deg"], frac)

    breathe = act["breathe_amp"] * math.sin(2.0 * math.pi * act["breathe_hz"] * t)
    sway = act["sway_deg"] * math.sin(2.0 * math.pi * act["sway_hz"] * t)
    sx *= (1.0 - breathe * 0.45)
    sy *= (1.0 + breathe)
    rot += sway

    # Anchor the resting bounds to the floor. A central object pivot must
    # rotate in place, not push the lower half of the drawing below the floor.
    origin_x = cx + (piv_x_frac - .5) * actor_w
    origin_y = ground_y - (1.0 - piv_y_frac) * actor_h
    piv_x_vb = vx + vw * piv_x_frac
    piv_y_vb = vy + vh * piv_y_frac

    # Ground shadow responds dynamically to vertical lift
    shadow_svg = ""
    sh = plan["ground_shadow"]
    if sh.get("enabled") and not transparent:
        lift_ratio = max(0.0, -ty / max(1.0, actor_h * 0.35))
        sh_rx = actor_w * 0.36 * max(0.45, 1.0 - 0.42 * lift_ratio)
        sh_ry = max(6.0, actor_h * 0.032 * max(0.45, 1.0 - 0.42 * lift_ratio))
        sh_op = sh["opacity"] * max(0.25, 1.0 - 0.60 * lift_ratio)
        contact = sh.get("contact")
        if contact:
            foot_x = cx + tx + actor_w * (contact[0] - .5)
            foot_y = ground_y - actor_h * (1 - contact[1])
            shadow_svg = (
                f'<defs><radialGradient id="motionGroundFade">'
                f'<stop stop-color="{sh["color"]}" stop-opacity="{min(1, sh_op*1.8):.3f}"/>'
                f'<stop offset="1" stop-color="{sh["color"]}" stop-opacity="0"/></radialGradient></defs>'
                f'<ellipse cx="{foot_x:.1f}" cy="{foot_y:.1f}" rx="{sh_rx:.1f}" '
                f'ry="{sh_ry:.1f}" fill="url(#motionGroundFade)"/>'
            )
        else:
            shadow_svg = (
                f'<ellipse cx="{cx + tx:.1f}" cy="{ground_y + 4:.1f}" '
                f'rx="{sh_rx:.1f}" ry="{sh_ry:.1f}" fill="{sh["color"]}" opacity="{sh_op:.3f}"/>'
            )

    # Background layer
    bg_svg = ""
    if not transparent and bg_style != "transparent":
        bg = plan["background"]
        blob_shift = math.sin(2.0 * math.pi * t * 0.25) * 18.0
        bg_svg = f"""
  <defs>
    <linearGradient id="svgmBgGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{bg['top']}"/>
      <stop offset="100%" stop-color="{bg['bottom']}"/>
    </linearGradient>
    <radialGradient id="svgmGlow" cx="50%" cy="45%" r="55%">
      <stop offset="0%" stop-color="{bg['accent']}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{bg['accent']}" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="{width}" height="{height}" fill="url(#svgmBgGrad)"/>
  <circle cx="{cx + blob_shift:.1f}" cy="{height * 0.46:.1f}" r="{min(width, height) * 0.52:.1f}" fill="url(#svgmGlow)"/>"""

    fx_svg = _render_fx_svg(plan.get("fx") or [], frac, t, width, height, cx + tx, ground_y + ty, actor_h)

    animated_inner = inner_svg

    def _inject_group_transform(xml_str: str, lid: str, tf: str, lop: float = 1.0) -> str:
        pat = re.compile(rf'(<g\b[^>]*\bid="{re.escape(lid)}"[^>]*)(>)')

        parent = (plan.get("part_rig") or {}).get("ancestors", {}).get(lid)
        if parent and tf:
            tf = f"{parent[1]} {tf} {parent[0]}"

        def _inject(m):
            head, close = m.group(1), m.group(2)
            if tf:
                if re.search(r'\btransform="', head):
                    head = re.sub(r'\btransform="([^"]*)"', lambda tm: f'transform="{tf} {tm.group(1)}"', head, count=1)
                else:
                    head += f' transform="{tf}"'
            if abs(lop - 1.0) >= 1e-3:
                if re.search(r'\bopacity="', head):
                    head = re.sub(r'\bopacity="[^"]*"', f'opacity="{lop:.3f}"', head, count=1)
                else:
                    head += f' opacity="{lop:.3f}"'
            return head + close

        return pat.sub(_inject, xml_str, count=1)

    def _mk_tf(px: float, py: float, dx: float = 0.0, dy: float = 0.0, rot_d: float = 0.0, sx_v: float = 1.0, sy_v: float = 1.0) -> str:
        if (
            abs(dx) < 1e-3 and abs(dy) < 1e-3 and abs(rot_d) < 1e-3
            and abs(sx_v - 1.0) < 1e-4 and abs(sy_v - 1.0) < 1e-4
        ):
            return ""
        return (
            f"translate({px + dx:.2f},{py + dy:.2f}) "
            f"rotate({rot_d:.3f}) "
            f"scale({sx_v:.5f},{sy_v:.5f}) "
            f"translate({-px:.2f},{-py:.2f})"
        )

    part_motions = plan.get("part_motions") or {}
    part_rig = plan.get("part_rig") or {}
    if part_motions and part_rig:
        slots = part_rig.get("slots") or {}
        pivots = part_rig.get("pivots") or {}

        ub_tf = ""
        if "upper_body" in part_motions and "upper_body" in pivots:
            pm = part_motions["upper_body"]
            px, py = pivots["upper_body"]
            ub_tf = _mk_tf(px, py, dy=_eval_track(pm.get("translate_y", []), frac), rot_d=_eval_track(pm.get("rotate_deg", []), frac))

        hd_tf = ""
        if "head" in part_motions and "head" in pivots and "head_region" not in part_rig:
            pm = part_motions["head"]
            px, py = pivots["head"]
            hd_tf = _mk_tf(px, py, dy=_eval_track(pm.get("translate_y", []), frac), rot_d=_eval_track(pm.get("rotate_deg", []), frac))

        ey_tf = ""
        if "eyes_blink" in part_motions and "eyes_blink" in pivots:
            pm = part_motions["eyes_blink"]
            px, py = pivots["eyes_blink"]
            ey_tf = _mk_tf(px, py, sy_v=_eval_track(pm.get("scale_y", []), frac))

        hb_tf = ""
        if "hair_back" in part_motions and "hair_back" in pivots:
            pm = part_motions["hair_back"]
            px, py = pivots["hair_back"]
            hb_tf = _mk_tf(px, py, rot_d=_eval_track(pm.get("rotate_deg", []), frac))

        def _join_tf(*tfs: str) -> str:
            return " ".join(x for x in tfs if x)

        for lid in slots.get("torso") or []:
            tf = _join_tf(ub_tf)
            if tf:
                animated_inner = _inject_group_transform(animated_inner, lid, tf)
        for lid in slots.get("head_part") or []:
            tf = _join_tf(ub_tf, hd_tf)
            if tf:
                animated_inner = _inject_group_transform(animated_inner, lid, tf)
        for lid, (px, py) in part_rig.get("blink_centers", {}).items():
            track = part_motions.get("eyes_blink", {}).get("scale_y", [])
            if track:
                openness = _eval_track(track, frac)
                if openness < .999:
                    # Slide the eyelids over the intact iris, with a short fully closed phase.
                    w, h, slope = part_rig["blink_geometry"][lid]
                    gap = max(0., (openness - .33) / .67)
                    y = py + h * .12 * (1 - gap)
                    x0, x1 = px - w*.5, px + w*.5
                    y0, y1 = y - slope*w*.5, y + slope*w*.5
                    bend = h*.22*(1-gap)
                    arch = f"M{x0} {y0} Q{px} {y + bend - h*gap*1.55} {x1} {y1}"
                    aperture = f"{arch} Q{px} {y + bend + h*gap*1.55} {x0} {y0} Z"
                    mask = f'<clipPath id="lid-{lid}"><path d="{aperture}"/></clipPath>'
                    # Inset the eyelid stroke while keeping the iris clip full width.
                    half = w*.36
                    lid_curve = (f"M{px-half} {y-slope*half} Q{px} {y+bend-h*gap*1.55} "
                                 f"{px+half} {y+slope*half}")
                    line = f'<path d="{lid_curve}" fill="none" stroke="#120e12" stroke-linecap="round" stroke-width="{w*.061}" opacity="{1-gap}"/>'
                    outline = part_rig.get("blink_outline", {}).get(lid)
                    if outline:
                        contour = ET.tostring(ET.Element("path", {"d": outline}), encoding="unicode")
                        mask += f'<clipPath id="eye-edge-{lid}">{contour}</clipPath>'
                        line = f'<g clip-path="url(#eye-edge-{lid})">{line}</g>'
                    attr = f'clip-path="url(#lid-{lid})"' if gap else 'visibility="hidden"'
                    animated_inner = animated_inner.replace(f'<g id="{lid}"', f'{mask}{line}<g id="{lid}" {attr}', 1)
        for lid in slots.get("eyes") or []:
            tf = _join_tf(ub_tf, hd_tf, ey_tf)
            if tf:
                animated_inner = _inject_group_transform(animated_inner, lid, tf)
        for lid in slots.get("hair_back") or []:
            tf = _join_tf(ub_tf, hd_tf, hb_tf)
            if tf:
                animated_inner = _inject_group_transform(animated_inner, lid, tf)
        for arm_key in ("arm_near", "arm_far", "arm_left", "arm_right"):
            arm_tf = ""
            if arm_key in part_motions and arm_key in pivots:
                pm = part_motions[arm_key]
                px, py = pivots[arm_key]
                arm_tf = _mk_tf(px, py, rot_d=_eval_track(pm.get("rotate_deg", []), frac))
            for lid in slots.get(arm_key) or []:
                tf = _join_tf(ub_tf, arm_tf)
                if tf:
                    animated_inner = _inject_group_transform(animated_inner, lid, tf)
    else:
        layer_motions = plan.get("layer_motions") or []
        if layer_motions:
            for lm in layer_motions:
                lid = lm["id"]
                lpx, lpy = lm["pivot"]
                ldx = _eval_track(lm["translate_x"], frac)
                ldy = _eval_track(lm["translate_y"], frac)
                lrot = _eval_track(lm["rotate_deg"], frac)
                lsx = _eval_track(lm["scale_x"], frac)
                lsy = _eval_track(lm["scale_y"], frac)
                lop = _eval_track(lm["opacity"], frac)
                tf = _mk_tf(lpx, lpy, dx=ldx, dy=ldy, rot_d=lrot, sx_v=lsx, sy_v=lsy)
                if not tf and abs(lop - 1.0) < 1e-3:
                    continue
                animated_inner = _inject_group_transform(animated_inner, lid, tf, lop)

    if crop and crop["kind"] == "bust":
        # Continue only the lowest garment band to the lower frame edge. Preserve
        # the silhouette and neckline above it, including authored clipping paths.
        edge = vy + vh*crop["bottom"]
        band = .046*vh
        start = edge-band
        extension = max(.36*vh, (height-ground_y)/base_scale+.27*vh)
        margin = .12*vw
        animated_inner = (
            f'<defs><g id="motion-bust-source">{animated_inner}</g></defs>'
            f'<svg x="{vx-margin}" y="{vy}" width="{vw+2*margin}" height="{start-vy}" overflow="hidden" '
            f'viewBox="{vx-margin} {vy} {vw+2*margin} {start-vy}"><use xlink:href="#motion-bust-source"/></svg>'
            f'<svg x="{vx-margin}" y="{start-1.5}" width="{vw+2*margin}" height="{extension}" overflow="hidden" '
            f'viewBox="{vx-margin} {start} {vw+2*margin} {band*.89}" preserveAspectRatio="none">'
            f'<use xlink:href="#motion-bust-source"/></svg>')

    actor_transform = (
        f"translate({origin_x + tx:.2f},{origin_y + ty:.2f}) "
        f"rotate({rot:.3f}) "
        f"scale({sx * base_scale:.5f},{sy * base_scale:.5f}) "
        f"translate({-piv_x_vb:.2f},{-piv_y_vb:.2f})"
    )
    cam_transform = (
        f"translate({width * 0.5 + cam_px:.2f},{height * 0.5 + cam_py:.2f}) "
        f"rotate({cam_tilt:.3f}) "
        f"scale({cam_zoom:.5f}) "
        f"translate({-width * 0.5:.2f},{-height * 0.5:.2f})"
    )

    doc = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
{bg_svg}
  <g transform="{cam_transform}">
    {shadow_svg}
    <g transform="{actor_transform}">
      {animated_inner}
    </g>
    {fx_svg}
  </g>
</svg>"""
    return doc.encode("utf-8")


def _build_staging_sheet(frames: list[Image.Image], duration: float, out_path: Path) -> None:
    if not frames:
        return
    cols, rows = 4, 2
    n = min(len(frames), cols * rows)
    tw, th = frames[0].size
    scale = min(1.0, 320.0 / max(1, tw))
    cw, ch = max(1, round(tw * scale)), max(1, round(th * scale))
    sheet = Image.new("RGB", (cw * cols, (ch + 20) * rows), (20, 26, 28))
    draw = ImageDraw.Draw(sheet)
    for idx in range(n):
        im = frames[idx].convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        x, y = c * cw, r * (ch + 20)
        sheet.paste(im, (x, y))
        ts = (idx / max(1, n - 1)) * duration
        draw.text((x + 6, y + ch + 3), f"{ts:.2f}s", fill=(180, 210, 200))
    sheet.save(out_path, "JPEG", quality=90)


def _attach_animal_details(svg, plan):
    """Attach sibling detail strokes to existing motion groups, preserving paint order."""
    rig = plan.get("part_rig") or {}
    slots = rig.get("slots", {})
    if not slots.get("head_part"):
        return svg, plan
    root = ET.fromstring(svg)
    groups = {g.get("id"): g for g in root if g.tag.split("}")[-1] == "g"}
    details = [name for name in groups if name and re.search(
        r"(^|[-_])(whiskers?|muzzle|snout|nose|mouth|cheeks?)($|[-_])", name, re.I)]
    if not details and "fur-details" not in groups:
        return svg, plan
    plan = copy.deepcopy(plan)
    slots = plan["part_rig"]["slots"]
    for name in details:
        if not any(name in ids for ids in slots.values()):
            slots["head_part"].append(name)
    # Some vector responses group both eyes and the muzzle together. Only split
    # a matched pair of eye contours ending in paired catchlights on each side.
    eyes = groups.get("eyes")
    if eyes is not None and "eyes" in slots.get("eyes", []) and not eyes.get("transform"):
        parts = list(eyes)
        highlights = [i for i, el in enumerate(parts) if el.tag.split("}")[-1] == "ellipse"]
        split = end = 0
        if len(highlights) == 4:
            a, b, c, d = highlights
            if a > 0 and b == a+1 and c == a+b+1 and d == c+1 and all(
                el.tag.split("}")[-1] == "path" for el in parts[d+1:]
            ):
                split, end = b+1, d+1
        # Asymmetric highlights. Split only two complete, disjoint eye stacks.
        if not split and len(parts) >= 4 and len(parts)%2 == 0:
            middle = len(parts)//2
            boxes = [_estimate_element_bbox(el, _parse_viewbox(root)) for el in parts]
            if (max(bb[2] for bb in boxes[:middle]) < min(bb[0] for bb in boxes[middle:])
                    and parts[0].tag.endswith("path") and parts[middle].tag.endswith("path")):
                split, end = middle, len(parts)
        if split and all(k not in groups for k in ("blink-left", "blink-right")):
            bounds = [_estimate_element_bbox(parts[i], _parse_viewbox(root)) for i in (0, split)]
            if bounds[0][2] < bounds[1][0]:
                slots["eyes"].remove("eyes")
                slope = ((bounds[1][1]+bounds[1][3]) - (bounds[0][1]+bounds[0][3])) / (
                    (bounds[1][0]+bounds[1][2]) - (bounds[0][0]+bounds[0][2]))
                for index, (name, children, box) in enumerate(zip(
                    ("blink-left", "blink-right"), (parts[:split], parts[split:end]), bounds
                )):
                    wrapper = ET.Element(eyes.tag, {"id": name})
                    for child in children:
                        eyes.remove(child)
                        wrapper.append(child)
                    eyes.insert(index, wrapper)
                    if children[0].get("d") and not children[0].get("transform"):
                        plan["part_rig"].setdefault("blink_outline", {})[name] = children[0].get("d")
                    plan["part_rig"].setdefault("blink_geometry", {})[name] = [
                        box[2]-box[0], box[3]-box[1], slope]
                    plan["part_rig"].setdefault("blink_centers", {})[name] = [
                        (box[0]+box[2])/2, (box[1]+box[3])/2]
                slots["head_part"].append("eyes")
    fur = groups.get("fur-details")
    pivot = rig.get("pivots", {}).get("head")
    if fur is not None and pivot and not fur.get("transform") and "fur-details" not in slots["head_part"]:
        vb = _parse_viewbox(root)
        parents = [fur] + [g for g in fur if g.tag.endswith("}g") and not g.get("transform") and not g.get("id")]
        for n, parent in enumerate(parents):
            for i, path in enumerate(list(parent)):
                if path.tag.split("}")[-1] != "path" or path.get("transform"):
                    continue
                _, y0, _, y1 = _estimate_element_bbox(path, vb)
                name = f"bound-fur-{n}-{i}"
                if name in groups:
                    continue
                slot = "head_part" if y1 <= pivot[1] else "torso"
                wrapper = ET.Element(fur.tag, {"id": name})
                parent.remove(path)
                wrapper.append(path)
                parent.insert(i, wrapper)
                slots.setdefault(slot, []).append(name)
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    return ET.tostring(root, encoding="utf-8"), plan


def render_svg_motion_video(
    svg_bytes: bytes,
    plan: dict,
    out_path: Path,
    *,
    duration: float = 5.0,
    fps: int = 30,
    aspect: str = "9:16",
    bg_style: str = "studio",
    fmt: str = "mp4",
    transparent: bool = False,
    staging_path: Path | None = None,
) -> dict:
    """Render all frames in parallel with resvg_py and encode via FFmpeg."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = ASPECT_SIZES.get(aspect, (540, 960))
    dur = max(1.0, min(15.0, float(duration)))
    fps = int(max(12, min(30, fps)))
    total_frames = max(12, int(round(dur * fps)))
    use_alpha = bool(transparent or bg_style == "transparent" or fmt == "webm")

    try:
        from .svg_cleanup import _strip_backdrop_and_tighten_viewbox
        svg_bytes, _ = _strip_backdrop_and_tighten_viewbox(svg_bytes)
    except Exception:
        pass
    svg_bytes, plan = _attach_animal_details(svg_bytes, plan)
    inner_svg, vb = _extract_svg_inner(svg_bytes)
    rig = plan.get("part_rig") or {}
    head = plan.get("part_motions", {}).get("head")
    skin = None
    dynamics = plan.get("dynamics")
    if dynamics and dynamics["groups"]:
        from .svg_skin import HeadSkin
        skin = HeadSkin(svg_bytes, dict(rig, head_region=dynamics["face"]), dynamics["groups"])
    elif head and "head_region" in rig:
        from .svg_skin import HeadSkin
        skin = HeadSkin(svg_bytes, rig)
        # Account for transparent viewBox padding and an off-centre stance.
        scale = 512 / max(vb[2:])
        pw, ph = (max(1, round(side*scale)) for side in vb[2:])
        alpha = raster(svg_bytes, pw, ph).getchannel("A").point(lambda x: 255 if x > 96 else 0)
        bounds = alpha.getbbox()
        if bounds:
            y = bounds[3]
            foot = alpha.crop((0, max(0, y-round(ph*.018)-1), pw, y)).getbbox()
            contact = [(foot[0]+foot[2])/(2*pw), y/ph]
            plan = dict(plan, ground_shadow=dict(plan["ground_shadow"], contact=contact))
    t0 = time.perf_counter()

    def _render_one(idx: int) -> bytes:
        inner = inner_svg
        if skin is not None and dynamics:
            inner = skin.flow(dynamics["frames"][idx])
        elif skin is not None:
            frac = idx / max(1, total_frames-1)
            inner = skin.pose(_eval_track(head["rotate_deg"], frac), _eval_track(head["translate_y"], frac))
        f_svg = build_frame_svg(
            inner, vb, plan,
            frame_idx=idx, total_frames=total_frames, fps=fps,
            width=width, height=height, bg_style=bg_style, transparent=use_alpha,
        )
        im = raster(f_svg, width, height)
        if im.size != (width, height):
            im = im.resize((width, height), Image.Resampling.LANCZOS)
        return im.convert("RGBA").tobytes()

    workers = max(2, min(8, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        raw_frames = list(pool.map(_render_one, range(total_frames)))

    quality = {}
    if dynamics and dynamics["jump"]:
        from .svg_portrait import inspect_flight
        quality["flight"] = inspect_flight(raw_frames, width, height, use_alpha)
    if staging_path is not None:
        sample_indices = [round(i * (total_frames - 1) / 7) for i in range(8)]
        sample_imgs = [Image.frombytes("RGBA", (width, height), raw_frames[i]) for i in sample_indices]
        _build_staging_sheet(sample_imgs, dur, Path(staging_path))

    with tempfile.TemporaryDirectory(dir=out_path.parent) as scratch:
        tmp_out = Path(scratch) / f"film.{fmt}"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgba",
            "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "pipe:0",
        ]
        if fmt == "mp4":
            cmd += [
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "fast", "-crf", "18", "-movflags", "+faststart",
                str(tmp_out),
            ]
        elif fmt == "webm":
            cmd += ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "24", str(tmp_out)]
        elif fmt == "gif":
            cmd += ["-vf", "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse", str(tmp_out)]
        elif fmt == "webp":
            cmd += ["-c:v", "libwebp", "-loop", "0", "-quality", "85", str(tmp_out)]
        else:
            raise ValueError(f"Unsupported format: {fmt}")

        proc = subprocess.Popen(cmd, env=render_env(), stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for fb in raw_frames:
            proc.stdin.write(fb)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait(timeout=120)
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed ({rc}): {stderr[:300]}")
        tmp_out.replace(out_path)

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": round(total_frames / fps, 3),
        "format": fmt,
        "transparent": use_alpha,
        "binding": "svg-layers",
        "planner": plan.get("planner"),
        "render_seconds": elapsed,
        **quality,
    }
