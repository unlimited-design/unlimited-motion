"""Render an SVG studio backdrop from the supplied palette."""
from pathlib import Path

import numpy as np


DEFAULT_LOOK = {
    "mood": "warm-editorial-studio",
    "bg_top": "#f6f3ee",
    "bg_bottom": "#ebe5dc",
    "key_glow": "#fffdf9",
    "rim_accent": "#e9dfd1",
    "floor_tone": "#e3dcd2",
    "floor_deep": "#d5cdc1",
    "horizon_line": "#d9d1c5",
    "shadow_tint": "#362e28",
    "grid_color": "#cbc3b7",
}


def _rgb_to_hex(r, g, b):
    return f"#{int(np.clip(round(r), 0, 255)):02x}{int(np.clip(round(g), 0, 255)):02x}{int(np.clip(round(b), 0, 255)):02x}"


def _parse_hex_rgb(hx, fallback=(235, 229, 220)):
    if isinstance(hx, str):
        s = hx.strip().lstrip("#")
        if len(s) == 6:
            try:
                return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
            except ValueError:
                return fallback
    return fallback


def _blend_hex(hex_a, hex_b, weight=0.5):
    ra, ga, ba = _parse_hex_rgb(hex_a)
    rb, gb, bb = _parse_hex_rgb(hex_b)
    w = float(np.clip(weight, 0.0, 1.0))
    return _rgb_to_hex(ra * (1.0 - w) + rb * w, ga * (1.0 - w) + gb * w, ba * (1.0 - w) + bb * w)


def build_studio_plate_svg(look=None, framing="full"):
    """Build a crisp editorial studio cyclorama SVG (1800x540 world plate).

    Features ONE continuous vertical infinity-cove gradient across 0..540 with zero hard
    horizon seams, a soft radial key spotlight + rim halo behind the actor (world x=480),
    and a full-bleed soft floor bounce radial gradient on full-body stages.
    """
    pal = {**DEFAULT_LOOK, **(look or {})}
    floor_deep = pal.get("floor_deep") or pal["floor_tone"]
    cove_mid = _blend_hex(pal["bg_bottom"], pal["floor_tone"], 0.5)
    floor_bounce = (
        '\n  <rect width="1800" height="540" fill="url(#floorBounce)"/>'
        if framing != "upper-body"
        else ""
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1800 540">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{pal['bg_top']}"/>
      <stop offset="52%" stop-color="{pal['bg_bottom']}"/>
      <stop offset="76%" stop-color="{cove_mid}"/>
      <stop offset="90%" stop-color="{pal['floor_tone']}"/>
      <stop offset="100%" stop-color="{floor_deep}"/>
    </linearGradient>
    <radialGradient id="keySoftbox" gradientUnits="userSpaceOnUse" cx="480" cy="228" r="420">
      <stop offset="0%" stop-color="{pal['key_glow']}" stop-opacity="0.82"/>
      <stop offset="56%" stop-color="{pal['key_glow']}" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="{pal['bg_bottom']}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="rimHalo" gradientUnits="userSpaceOnUse" cx="480" cy="175" r="280">
      <stop offset="0%" stop-color="{pal['rim_accent']}" stop-opacity="0.26"/>
      <stop offset="65%" stop-color="{pal['rim_accent']}" stop-opacity="0.06"/>
      <stop offset="100%" stop-color="{pal['rim_accent']}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="floorBounce" gradientUnits="userSpaceOnUse" cx="480" cy="462" r="340">
      <stop offset="0%" stop-color="{pal['key_glow']}" stop-opacity="0.32"/>
      <stop offset="55%" stop-color="{pal['key_glow']}" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="{pal['floor_tone']}" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="1800" height="540" fill="url(#bgGrad)"/>
  <rect width="1800" height="540" fill="url(#keySoftbox)"/>
  <rect width="1800" height="540" fill="url(#rimHalo)"/>{floor_bounce}
</svg>
"""


def _layers_for(bg_style, framing, bg_dir, look):
    if bg_style == "transparent":
        return []
    if bg_style == "studio":
        if bg_dir is not None:
            Path(bg_dir).mkdir(parents=True, exist_ok=True)
            studio_file = Path(bg_dir) / "studio-plate.svg"
            studio_file.write_text(build_studio_plate_svg(look=look, framing=framing), encoding="utf-8")
            return [{"asset": str(studio_file), "depth": 0.14}]
        return [{"asset": "builtin:sky", "depth": 0.05}]
    return [
        {"asset": "builtin:sky", "depth": 0.04}, {"asset": "builtin:ranges", "depth": 0.16},
        {"asset": "builtin:lake", "depth": 0.34}, {"asset": "builtin:wood", "depth": 0.62},
        {"asset": "builtin:road", "depth": 1.0}, {"asset": "builtin:verge", "depth": 1.18, "front": True},
    ]
