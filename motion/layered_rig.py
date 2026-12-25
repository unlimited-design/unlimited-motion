"""Validate local artwork and normalize layered human and animal rigs."""
from __future__ import annotations

import re
from typing import Any

def validate_art(part):
    import re
    import xml.etree.ElementTree as ET

    tags = {
        "g",
        "path",
        "ellipse",
        "circle",
        "rect",
        "polygon",
        "polyline",
        "line",
        "defs",
        "linearGradient",
        "radialGradient",
        "stop",
    }
    attrs = {
        "id",
        "d",
        "x",
        "y",
        "rx",
        "ry",
        "cx",
        "cy",
        "r",
        "x1",
        "x2",
        "y1",
        "y2",
        "fx",
        "fy",
        "points",
        "width",
        "height",
        "transform",
        "fill",
        "stroke",
        "opacity",
        "fill-opacity",
        "stroke-opacity",
        "stroke-width",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-dasharray",
        "fill-rule",
        "stop-color",
        "stop-opacity",
        "offset",
        "gradientUnits",
        "gradientTransform",
    }
    if (
        not isinstance(part, str)
        or not part.strip()
        or "<!" in part
        or "<?" in part
        or len(part) > 100000
    ):
        raise ValueError("Invalid SVG fragment")
    try:
        root = ET.fromstring("<g>" + part + "</g>")
    except ET.ParseError as exc:
        # The layered rig generator retries invalid art once on ValueError.
        raise ValueError(f"Malformed SVG fragment: {exc}") from exc
    for el in root.iter():
        if (
            el.tag not in tags
            or set(el.attrib) - attrs
            or (el.text or "").strip()
            or (el.tail or "").strip()
        ):
            raise ValueError(
                f"Unsupported SVG content {el.tag} {set(el.attrib) - attrs}"
            )
        for val in el.attrib.values():
            if "url" in val.lower() and not re.fullmatch(r"url\(#[\w-]+\)", val):
                raise ValueError("Non-local SVG reference")


HUMAN_ORDER = (
    "farArm",
    "farSleeve",
    "farThigh",
    "farShoe",
    "farShin",
    "nearThigh",
    "nearShoe",
    "nearShin",
    "hairBack",
    "torso",
    "head",
    "nearArm",
    "nearSleeve",
)

# The white tiger renderer builds all four limbs from the rig at frame time.
TIGER_LAYERS = ("tail", "body", "neck", "head")

QUADRUPED_ORDER = (
    "farFrontUpper",
    "farFrontLower",
    "farHindUpper",
    "farHindLower",
    *TIGER_LAYERS,
    "nearFrontUpper",
    "nearFrontLower",
    "nearHindUpper",
    "nearHindLower",
)

def _bounded(val: Any, low: float, high: float, name: str) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not (low <= float(val) <= high):
        raise ValueError(f"Layered rig '{name}' outside [{low}, {high}]: {val!r}")
    return float(val)


def validate_layered_human(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a layered human rig specification."""
    rig = data.get("rig")
    layers = data.get("layers")
    if not isinstance(rig, dict) or not isinstance(layers, dict):
        raise ValueError("Layered human rig missing 'rig' or 'layers'.")
    thigh = _bounded(rig.get("thigh"), 84, 108, "thigh")
    shin = _bounded(rig.get("shin"), 84, 108, "shin")
    _bounded(thigh + shin, 172, 212, "thigh+shin")
    upper_arm = _bounded(rig.get("upperArm"), 52, 78, "upperArm")
    forearm = _bounded(rig.get("forearm"), 52, 78, "forearm")
    shoe_bottom = _bounded(rig.get("shoeBottom", 17), 10, 26, "shoeBottom")
    toe_x = _bounded(rig.get("toeX", 39), 24, 52, "toeX")
    heel_x = _bounded(rig.get("heelX", -15), -28, -6, "heelX")

    def _pt(key: str, xl: float, xh: float, yl: float, yh: float) -> list[float]:
        p = rig.get(key)
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"Layered human rig missing point {key}")
        return [_bounded(p[0], xl, xh, f"{key}[0]"), _bounded(p[1], yl, yh, f"{key}[1]")]

    shoulder = _pt("shoulder", -40, 40, -175, -80)
    neck = _pt("neck", -40, 40, -185, -90)
    hair_tie = _pt("hairTie", -60, 30, -90, 30)

    clean_layers: dict[str, str] = {}
    for key in HUMAN_ORDER:
        frag = layers.get(key, "")
        if key == "hairBack" and (frag is None or not str(frag).strip()):
            clean_layers[key] = ""
            continue
        validate_art(frag)
        clean_layers[key] = str(frag)
    if layers.get("nearGrip"):
        validate_art(layers["nearGrip"])
        clean_layers["nearGrip"] = str(layers["nearGrip"])

    stride_ratio = float(data.get("stride_per_height") or 0.56)
    stride_ratio = max(0.38, min(0.75, stride_ratio))
    return {
        "kind": "layered_human",
        "stride": round(400.0 * stride_ratio, 2),
        "stride_per_height": round(stride_ratio, 4),
        "rig": {
            "thigh": thigh,
            "shin": shin,
            "upperArm": upper_arm,
            "forearm": forearm,
            "shoulder": shoulder,
            "neck": neck,
            "hairTie": hair_tie,
            "shoeBottom": shoe_bottom,
            "toeX": toe_x,
            "heelX": heel_x,
        },
        "layers": clean_layers,
    }

def validate_layered_quadruped(data: dict[str, Any], *, interaction: str | None = None) -> dict[str, Any]:
    """Validate and normalize a layered quadruped rig specification."""
    rig = data.get("rig")
    layers = data.get("layers")
    if not isinstance(rig, dict) or not isinstance(layers, dict):
        raise ValueError("Layered quadruped rig missing 'rig' or 'layers'.")

    def _pt(key: str, xl: float, xh: float, yl: float, yh: float) -> list[float]:
        p = rig.get(key)
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"Layered quadruped rig missing point {key}")
        return [_bounded(p[0], xl, xh, f"{key}[0]"), _bounded(p[1], yl, yh, f"{key}[1]")]

    paw_bottom = _bounded(rig.get("pawBottom", 12), 2, 36, "pawBottom")

    def _hip(side: str, xl: float, xh: float, upper: float, lower: float) -> list[float]:
        # Keep the standing pose at 97% reach. Clamping Y alone would change the knee bend.
        ymin, ymax = -320, -40
        x, _ = _pt(f"{side}Hip", xl, xh, ymin, ymax)
        y = -round((upper + lower) * 0.97 + paw_bottom, 2)
        field = f"{side}Hip[1] derived from {side}Upper, {side}Lower and pawBottom"
        return [x, _bounded(y, ymin, ymax, field)]

    body_y = _bounded(rig.get("bodyY"), -360, -60, "bodyY")
    front_upper = _bounded(rig.get("frontUpper"), 25, 200, "frontUpper")
    front_lower = _bounded(rig.get("frontLower"), 25, 200, "frontLower")
    hind_upper = _bounded(rig.get("hindUpper"), 25, 200, "hindUpper")
    hind_lower = _bounded(rig.get("hindLower"), 25, 200, "hindLower")
    front_hip = _hip("front", 5, 240, front_upper, front_lower)
    hind_hip = _hip("hind", -240, -5, hind_upper, hind_lower)
    neck_base = _pt("neckBase", 10, 260, -360, -50)
    head_offset = _pt("headOffset", -60, 220, -280, 80)
    tail_base = _pt("tailBase", -260, -5, -360, -50)
    extra = {}
    if interaction == "splash":
        color = rig.get("trunkColor")
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError("rig.trunkColor 应为象鼻皮肤的六位十六进制色值")
        root = _pt("trunkRoot", 5, 135, -60, 100)
        if neck_base[1] + head_offset[1] + root[1] > -145:
            raise ValueError("鼻根过低，请校正头部坐标")
        extra["trunk"] = dict(root=root, color=color, radius=_bounded(rig.get("trunkRadius"), 12, 42, "trunkRadius"))
    elif interaction == "underpass":
        extra["crown"] = _bounded(rig.get("crown", 44), 16, 90, "crown")

    clean_layers: dict[str, str] = {}
    leap = interaction == "leap"
    for key in (TIGER_LAYERS if leap else QUADRUPED_ORDER):
        frag = layers.get(key, "")
        if not leap and key == "tail" and (frag is None or not str(frag).strip()):
            clean_layers[key] = ""
            continue
        validate_art(frag)
        clean_layers[key] = str(frag)

    stride_ratio = float(data.get("stride_per_height") or 0.48)
    stride_ratio = max(0.30, min(0.75, stride_ratio))
    species = str(data.get("species") or "quadruped").strip() or "quadruped"
    return {
        "kind": "layered_quadruped",
        "species": species,
        "stride": round(stride_ratio, 4),
        "stride_per_height": round(stride_ratio, 4),
        "rig": {
            "bodyY": body_y,
            "frontHip": front_hip,
            "hindHip": hind_hip,
            "frontUpper": front_upper,
            "frontLower": front_lower,
            "hindUpper": hind_upper,
            "hindLower": hind_lower,
            "pawBottom": paw_bottom,
            "neckBase": neck_base,
            "headOffset": head_offset,
            "tailBase": tail_base,
            **extra,
        },
        "layers": clean_layers,
    }
