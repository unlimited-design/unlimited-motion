"""SVG paint IDs, layer backgrounds and silhouette bounds used by Studio."""
import re
from xml.etree import ElementTree as ET

import numpy as np

from unlimited_motion.io import local, raster, svg_tree, viewbox


def _parse_hex_or_rgb(color_str):
    s = (color_str or "").strip().lower()
    if s in ("white", "#fff", "#ffffff"):
        return (255, 255, 255)
    if s in ("gray", "grey", "#7f7f7f", "#808080"):
        return (127, 127, 127)
    m = re.fullmatch(r"#([0-9a-f]{3}|[0-9a-f]{6})", s)
    if m:
        hx = m.group(1)
        if len(hx) == 3:
            return tuple(int(c * 2, 16) for c in hx)
        return tuple(int(hx[i:i + 2], 16) for i in (0, 2, 4))
    m2 = re.fullmatch(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", s)
    if m2:
        return (int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
    return None


def _is_neutral_bg_color(rgb):
    if rgb is None:
        return False
    r, g, b = rgb
    spread = max(r, g, b) - min(r, g, b)
    if spread > 18:
        return False
    # Neutral white (>=235) or #7f7f7f gray pad (105..150)
    lum = (r + g + b) / 3.0
    return lum >= 235 or (105 <= lum <= 150)


_STATIC_TAGS = {"defs", "title", "desc", "metadata", "style"}
_BG_GROUP_ID_RE = re.compile(
    r"(?:^|[-_])(background|backdrop|page[-_]?bg|canvas[-_]?bg|bg)(?:$|[-_])",
    re.IGNORECASE,
)


def _element_fill(el):
    fill = el.get("fill")
    if not fill and el.get("style"):
        m = re.search(r"fill\s*:\s*([^;]+)", el.get("style"), re.IGNORECASE)
        if m:
            fill = m.group(1).strip()
    return _parse_hex_or_rgb(fill)


def _parse_svg_len(val, ref):
    s = (val or "").strip().lower()
    if not s:
        return 0.0
    if s.endswith("%"):
        return float(s[:-1]) / 100.0 * ref
    if s.endswith("px"):
        return float(s[:-2])
    return float(s)


def _straight_path_bbox(d):
    """Return (min_x, min_y, max_x, max_y) for simple straight-edge polygon/rect paths."""
    d = (d or "").strip()
    if not d or len(d) > 120 or re.search(r"[CcQqSsTtAa]", d):
        return None
    tokens = re.findall(r"[MmLlHhVvZz]|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", d)
    pts = []
    cmd = None
    cx = cy = sx = sy = 0.0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
            continue
        if cmd in ("M", "m", "L", "l"):
            if i + 1 >= len(tokens) or tokens[i + 1].isalpha():
                return None
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd in ("m", "l"):
                cx, cy = cx + x, cy + y
            else:
                cx, cy = x, y
            if cmd in ("M", "m"):
                sx, sy = cx, cy
                cmd = "l" if cmd == "m" else "L"
            pts.append((cx, cy))
        elif cmd in ("H", "h"):
            x = float(tokens[i])
            i += 1
            cx = cx + x if cmd == "h" else x
            pts.append((cx, cy))
        elif cmd in ("V", "v"):
            y = float(tokens[i])
            i += 1
            cy = cy + y if cmd == "v" else y
            pts.append((cx, cy))
        else:
            return None
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _is_backdrop_shape(el, vw, vh, inherited_fill=None, *, min_w=0.65, min_h=0.65):
    tag = local(el.tag)
    rgb = _element_fill(el) or inherited_fill
    if not _is_neutral_bg_color(rgb):
        return False
    if tag == "rect":
        try:
            rw = _parse_svg_len(el.get("width"), vw)
            rh = _parse_svg_len(el.get("height"), vh)
            return rw >= vw * min_w and rh >= vh * min_h
        except ValueError:
            return False
    if tag == "path":
        bb = _straight_path_bbox(el.get("d"))
        if bb is not None:
            return (bb[2] - bb[0]) >= vw * min_w and (bb[3] - bb[1]) >= vh * min_h
    return False


def _is_neutral_bg_group(group, vw, vh, inherited_fill=None):
    eff_fill = _element_fill(group) or inherited_fill
    for child in list(group):
        tag = local(child.tag)
        if tag in _STATIC_TAGS:
            continue
        if tag == "g":
            if not _is_neutral_bg_group(child, vw, vh, eff_fill):
                return False
        elif not (
            _is_backdrop_shape(child, vw, vh, eff_fill, min_w=0.15, min_h=0.50)
            or _is_backdrop_shape(child, vw, vh, eff_fill, min_w=0.50, min_h=0.15)
        ):
            return False
    return True


def _has_drawable(el):
    for child in el:
        tag = local(child.tag)
        if tag in _STATIC_TAGS:
            continue
        if tag == "g":
            if _has_drawable(child):
                return True
        else:
            return True
    return False


def _strip_bg_groups(parent, vw, vh, inherited_fill=None):
    removed = 0
    eff_fill = _element_fill(parent) or inherited_fill
    for child in list(parent):
        tag = local(child.tag)
        if tag in _STATIC_TAGS:
            continue
        if tag == "g":
            gid = (child.get("id") or "").strip()
            if gid and _BG_GROUP_ID_RE.search(gid) and _is_neutral_bg_group(child, vw, vh, eff_fill):
                parent.remove(child)
                removed += 1
            else:
                removed += _strip_bg_groups(child, vw, vh, eff_fill)
    return removed


def _strip_leading_backdrops(parent, vw, vh, inherited_fill=None):
    removed = 0
    eff_fill = _element_fill(parent) or inherited_fill
    for child in list(parent):
        tag = local(child.tag)
        if tag in _STATIC_TAGS:
            continue
        if tag == "g":
            if not _has_drawable(child):
                continue
            sub_removed, hit_fg = _strip_leading_backdrops(child, vw, vh, eff_fill)
            removed += sub_removed
            if sub_removed > 0 and not _has_drawable(child):
                parent.remove(child)
            if hit_fg:
                return removed, True
        elif _is_backdrop_shape(child, vw, vh, eff_fill, min_w=0.65, min_h=0.65):
            parent.remove(child)
            removed += 1
        else:
            return removed, True
    return removed, False


def _deduplicate_svg_paint_ids(root):
    """Rename non-paint SVG elements whose id collides with a gradient/pattern/clipPath/mask/filter id.
    VLM SVG generators (e.g. Qianfan unlimited-svg) often emit both <linearGradient id="jacket">
    and <g id="jacket">, which causes resvg to resolve url(#jacket) to the <g> and render transparent.
    """
    paint_tags = {"linearGradient", "radialGradient", "pattern", "clipPath", "mask", "filter"}
    paint_ids = {
        el.get("id")
        for el in root.iter()
        if el.get("id") and (el.tag.rsplit("}", 1)[-1] if "}" in el.tag else el.tag) in paint_tags
    }
    if not paint_ids:
        return 0
    renamed = 0
    used_ids = {el.get("id") for el in root.iter() if el.get("id")}
    for el in root.iter():
        eid = el.get("id")
        tag = el.tag.rsplit("}", 1)[-1] if "}" in el.tag else el.tag
        if eid and eid in paint_ids and tag not in paint_tags:
            cand = f"{eid}-layer"
            n = 2
            while cand in used_ids:
                cand = f"{eid}-layer-{n}"
                n += 1
            el.set("id", cand)
            used_ids.add(cand)
            renamed += 1
    return renamed


def _strip_backdrop_and_tighten_viewbox(svg_bytes):
    """Remove nested/full-canvas gray/white backdrop groups & rects emitted by Unlimited-SVG
    and tighten viewBox around the visible character silhouette for accurate rigging.
    """
    root = svg_tree(svg_bytes)
    vx, vy, vw, vh = viewbox(root)

    _deduplicate_svg_paint_ids(root)
    removed_bg = _strip_bg_groups(root, vw, vh)
    lead_removed, _ = _strip_leading_backdrops(root, vw, vh)
    removed_bg += lead_removed

    candidate = ET.tostring(root, encoding="utf-8")
    # Probe visible silhouette bounds preserving aspect ratio to crop away backdrop margins
    scale = 384.0 / max(1.0, max(vw, vh))
    pw = max(1, round(vw * scale))
    ph = max(1, round(vh * scale))
    probe = raster(candidate, pw, ph)
    arr = np.asarray(probe)
    fg = arr[:, :, 3] > 20
    # Tighten unless an unstripped opaque solid border covers all 4 corners and >=98% of canvas
    if fg.any():
        ys, xs = np.nonzero(fg)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        all_corners_opaque = bool(fg[0, 0] and fg[0, -1] and fg[-1, 0] and fg[-1, -1])
        if not all_corners_opaque or (x1 - x0) < pw * 0.98 or (y1 - y0) < ph * 0.98:
            pad_x = max(2.0, (x1 - x0) * 0.03)
            pad_y = max(2.0, (y1 - y0) * 0.03)
            nvx = vx + ((x0 - pad_x) / pw) * vw
            nvy = vy + ((y0 - pad_y) / ph) * vh
            nvw = max(1.0, ((x1 - x0 + 2.0 * pad_x) / pw) * vw)
            nvh = max(1.0, ((y1 - y0 + 2.0 * pad_y) / ph) * vh)
            root.set("viewBox", f"{nvx:.2f} {nvy:.2f} {nvw:.2f} {nvh:.2f}")
            root.set("width", f"{round(nvw)}")
            root.set("height", f"{round(nvh)}")
            candidate = ET.tostring(root, encoding="utf-8")

    return candidate, {"removed_backdrop_elements": removed_bg}
