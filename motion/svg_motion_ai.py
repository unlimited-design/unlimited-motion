"""Local SVG analysis, track validation, tiling and frame rendering."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
from motion.settings import render_env
import tempfile
from .curves import _eval_track, _ease_in_out
import time
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from unlimited_motion.io import raster

ASPECT_SIZES = {
    "9:16": (540, 960),
    "3:4": (720, 960),
    "1:1": (720, 720),
    "16:9": (1280, 720),
}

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
    """Validate and clamp a native per-layer SVG Motion plan (no jelly squash)."""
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
