"""Articulated 2D character animation engine for studio.

Combines:
1. DWPose-133 full-body/upper-body skeleton fitting (`motion.autobind.fit_raster`)
2. Mask-aware geodesic 2D Dual-Complex mesh skinning (`motion.actor.Actor` / `MaskAwareSkinner`)
3. DWPose-133 68-point facial landmark blink + WAV RMS/word-gated viseme lip-sync (`motion.speaker_rig`)

Pre-renders transparent RGBA frame sequences per shot so Chromium's SVG stage can
mount a genuinely living, gesturing, lip-synced 2D illustrated presenter at 24fps.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _hex_to_rgb(code: str, fallback: tuple[int, int, int] = (235, 205, 185)) -> tuple[int, int, int]:
    s = str(code or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) == 6:
        try:
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        except ValueError:
            pass
    return fallback


def _ease_smooth(t: float, a: float, b: float) -> float:
    if b <= a:
        return 1.0 if t >= b else 0.0
    u = max(0.0, min(1.0, (t - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


def _speech_to_viseme(open_val: float, wide_val: float) -> str:
    if open_val < 0.08:
        return "rest"
    if open_val < 0.30:
        return "talk_e"
    if open_val < 0.62:
        return "talk_wide" if wide_val >= 1.02 else "talk_a"
    return "wow" if wide_val < 0.96 else "talk_a"


def _draw_face_variant(
    base_rgba: Image.Image,
    face_rig: dict[str, Any] | None,
    *,
    blink: bool,
    viseme: str,
) -> Image.Image:
    """Draw anti-aliased blink eyelids and expressive lip-sync mouth onto a copy of actor.flat."""
    if not face_rig or (not blink and viseme == "rest"):
        return base_rgba

    aw, ah = base_rgba.size
    # 2x supersampled overlay for crisp anti-aliased curves
    scale = 2
    ov = Image.new("RGBA", (aw * scale, ah * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")

    sr, sg, sb = _hex_to_rgb(face_rig.get("skin_color", "#f0d4c4"), (240, 212, 196))
    lr, lg, lb = _hex_to_rgb(face_rig.get("lip_color", "#d88a7e"), (216, 138, 126))

    if blink and face_rig.get("left_eye") and face_rig.get("right_eye"):
        for eye in (face_rig["left_eye"], face_rig["right_eye"]):
            ex = float(eye["x"]) * aw * scale
            ey = float(eye["y"]) * ah * scale
            erx = max(4.0, float(eye["rx"]) * aw * scale * 1.42)
            ery = max(3.0, float(eye["ry"]) * ah * scale * 1.65)
            draw.ellipse((ex - erx, ey - ery, ex + erx, ey + ery), fill=(sr, sg, sb, 250))
            arc_w = max(2, int(round(aw * scale * 0.0095)))
            draw.arc(
                (ex - erx * 0.72, ey - ery * 0.25, ex + erx * 0.72, ey + ery * 0.55),
                start=15,
                end=165,
                fill=(48, 32, 26, 245),
                width=arc_w,
            )

    if viseme != "rest" and face_rig.get("mouth"):
        mouth = face_rig["mouth"]
        # Locate the actual ink inside the landmark window. The detector often
        # centers a stylized smile several pixels below the painted lip.
        try:
            import cv2  # type: ignore
        except ImportError:
            cv2 = None

        x, y = mouth["x"] * aw, mouth["y"] * ah
        radius = max(2., mouth["rx"] * aw)
        x0, x1 = max(0, int(x-1.35*radius)), min(aw, math.ceil(x+1.35*radius))
        y0, y1 = max(0, int(y-.75*radius)), min(ah, math.ceil(y+.75*radius))
        patch = np.array(base_rgba.crop((x0, y0, x1, y1)))
        green = patch[:, :, 1].astype(float)
        yy, xx = np.indices(green.shape)
        region = ((xx+x0-x)/(1.13*radius))**2 + ((yy+y0-y)/(.57*radius))**2 < 1
        ink = region & (green < np.median(green) - 24) & (patch[:, :, 3] > 200)
        if ink.sum() >= 3:
            weights = np.maximum(0, np.median(green)-green[ink])
            x = x0 + np.average(xx[ink], weights=weights) + .5
            y = y0 + np.average(yy[ink], weights=weights) + .5
            lip = np.percentile(patch[ink, :3], 15, axis=0)
            lr, lg, lb = map(int, lip)
            if cv2 is not None:
                mask = cv2.dilate(ink.astype("uint8"), np.ones((3, 3), np.uint8))
                patch[:, :, :3] = cv2.inpaint(patch[:, :, :3], mask, 2, cv2.INPAINT_NS)
            else:
                padded = np.pad(ink, 1, mode="constant", constant_values=False)
                dilated = np.zeros_like(ink, dtype=bool)
                for dy in range(3):
                    for dx in range(3):
                        dilated |= padded[dy : dy + ink.shape[0], dx : dx + ink.shape[1]]
                rgb = patch[:, :, :3].astype(np.float32)
                valid = (~dilated) & (patch[:, :, 3] > 128)
                fill_rgb = np.median(rgb[valid], axis=0) if np.any(valid) else np.median(rgb, axis=0)
                rgb[dilated] = fill_rgb
                for _ in range(4):
                    pad_rgb = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
                    avg = (
                        pad_rgb[:-2, 1:-1]
                        + pad_rgb[2:, 1:-1]
                        + pad_rgb[1:-1, :-2]
                        + pad_rgb[1:-1, 2:]
                        + 0.7 * (pad_rgb[:-2, :-2] + pad_rgb[:-2, 2:] + pad_rgb[2:, :-2] + pad_rgb[2:, 2:])
                    ) / 6.8
                    rgb[dilated] = avg[dilated]
                patch[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
            base_rgba = base_rgba.copy()
            base_rgba.paste(Image.fromarray(patch), (x0, y0))

        # A curved upper lip and a deeper lower arc meet at the smile corners.
        width, height = {"talk_e": (.86, .22), "talk_a": (.77, .46),
                         "talk_wide": (.94, .36), "wow": (.52, .49)}[viseme]
        rx, ry = radius * width * scale, radius * height * scale
        mx, my = x * scale, y * scale
        u = np.linspace(-1, 1, 41)
        arc = np.sqrt(1 - u*u)
        center = my + ry*.27 - radius*scale*.15*u*u
        top = list(zip(mx + rx*u, center - ry*arc*.70))
        bottom = list(zip(mx + rx*u, center + ry*arc))
        contour = top + bottom[::-1]
        draw.polygon(contour, fill=(100, 42, 46, 255))
        if height > .3:
            draw.ellipse((mx-.52*rx, my+.49*ry, mx+.52*rx, my+1.05*ry),
                         fill=(196, 101, 100, 255))
        draw.line(contour, fill=(lr, lg, lb, 255), width=max(1, round(radius*scale*.09)))

    ov_small = ov.resize((aw, ah), Image.Resampling.LANCZOS)
    out = base_rgba.copy()
    out.alpha_composite(ov_small)
    # Strictly preserve original silhouette alpha so overlay never leaks outside chin/face
    out.putalpha(base_rgba.getchannel("A"))
    return out


def _apply_scene_lighting(
    sprite: Image.Image,
    theme: dict[str, Any] | None,
    *,
    rim_side: str = "right",
) -> Image.Image:
    """Harmonize character brightness, color temperature, and subtle rim-light with the SVG scene theme."""
    if not isinstance(theme, dict):
        return sprite
    bg_rgb = np.array(_hex_to_rgb(theme.get("bg", "#102030"), (16, 32, 48)), dtype=np.float32)
    accent_rgb = np.array(
        _hex_to_rgb(theme.get("accent") or theme.get("primary") or "#e8c47a", (232, 196, 122)),
        dtype=np.float32,
    )
    bg_lum = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
    if bg_lum > 165.0:
        # Bright daytime scene: only apply very light warmth
        return sprite

    # Dark/twilight/night scene: soften harsh studio white highlights and blend ambient + moonlight rim
    darkness = max(0.0, min(1.0, (165.0 - bg_lum) / 145.0))
    arr = np.asarray(sprite.convert("RGBA"), dtype=np.float32).copy()
    rgb = arr[:, :, :3]

    # Gentle exposure pull-down (~12-16% on deep night) + cool/warm ambient tint
    exposure = 1.0 - 0.14 * darkness
    ambient = np.clip(bg_rgb * 1.45 + 38.0, 40.0, 215.0)
    tint_strength = 0.16 * darkness
    toned = rgb * exposure
    toned = toned * (1.0 - tint_strength) + (0.68 * toned * (ambient / 255.0) + 0.32 * ambient) * tint_strength

    # Subtle moonlight/key rim along the silhouette edge facing the center of the stage
    a2d = arr[:, :, 3] > 28
    shift_x = 3 if rim_side == "left" else -3
    shifted = np.roll(a2d, shift_x, axis=1)
    if shift_x > 0:
        shifted[:, :shift_x] = False
    else:
        shifted[:, shift_x:] = False
    rim_mask = (a2d & ~shifted).astype(np.float32)[:, :, None]
    rim_strength = 0.24 * darkness
    toned = toned * (1.0 - rim_mask * rim_strength) + accent_rgb * (rim_mask * rim_strength)

    arr[:, :, :3] = np.clip(toned, 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


class ArticulatedSpeaker:
    """Reusable DWPose-133 + MaskAwareSkinner articulated 2D speaker rig."""

    def __init__(
        self,
        subject_png_path: Path,
        face_rig: dict[str, Any] | None = None,
        *,
        theme: dict[str, Any] | None = None,
        target_height: int = 500,
    ) -> None:
        from motion.actor import Actor
        from motion.autobind import fit_raster
        from motion.rig import preset

        self.subject_png_path = Path(subject_png_path)
        self.face_rig = face_rig
        self.theme = theme
        self.target_height = max(240, int(target_height))

        # Determine whether full-body or upper-body preset fits best
        with Image.open(self.subject_png_path) as im:
            rw, rh = im.size
        aspect = rw / max(1, rh)
        rig = preset("human")
        if aspect >= 0.88:
            rig.update(framing="upper-body", amplitude=0.0)
            for leg in ("hind", "hind_shin", "fore", "fore_shin"):
                rig["bones"].pop(leg, None)
        self.fit_report = fit_raster(self.subject_png_path, rig)
        self.rig = rig
        self.actor = Actor(None, rig, self.target_height, raster_path=self.subject_png_path)
        self.base_flat = self.actor.flat.copy()
        self.actor.flat = self.base_flat
        self.aw, self.ah = self.actor.size

        # Generous transparent padding around rest actor so raised/waving arms never clip
        self.pad_x = max(84, int(round(self.aw * 0.38)))
        self.pad_top = max(48, int(round(self.ah * 0.12)))
        self.pad_bottom = max(28, int(round(self.ah * 0.06)))
        self.canvas_w = self.aw + self.pad_x * 2
        self.canvas_h = self.ah + self.pad_top + self.pad_bottom
        self.variant_cache: dict[tuple[bool, str], Image.Image] = {}

    def _get_face_variant(self, blink: bool, viseme: str) -> Image.Image:
        key = (blink, viseme)
        if key not in self.variant_cache:
            variant = _draw_face_variant(
                self.base_flat,
                self.face_rig,
                blink=blink,
                viseme=viseme,
            )
            self.variant_cache[key] = _apply_scene_lighting(variant, self.theme)
        return self.variant_cache[key]

    def _compute_gesture_beats(self, duration: float, anchors: dict[str, Any] | None) -> list[float]:
        """Pick well-spaced gesture strike times synced to narration anchors (with early opening beat)."""
        raw_vals: list[float] = []
        for val in (anchors or {}).values():
            if isinstance(val, (int, float)):
                raw_vals.append(float(val))
            elif isinstance(val, dict):
                v = val.get("start", val.get("t", val.get("time")))
                if isinstance(v, (int, float)):
                    raw_vals.append(float(v))
        raw = sorted(t for t in raw_vals if 0.55 <= t <= max(0.7, duration - 0.85))
        beats: list[float] = []
        for t in raw:
            if not beats or (t - beats[-1]) >= 2.2:
                beats.append(t)
        # Ensure an early welcoming gesture beat around 1.1s so the opening never feels frozen
        if not beats or beats[0] > 1.8:
            early = min(1.15, max(0.65, duration * 0.18))
            beats = [early] + [b for b in beats if (b - early) >= 2.2]
        return beats[:3]

    def _compute_rest_arm_tuck(self) -> float:
        """Measure actual rest arm abduction angle from DWPose rig; keep tuck gentle to prevent waist overlap."""
        bones = self.rig.get("bones") or {}
        arm = bones.get("arm")
        if not arm or "start" not in arm or "end" not in arm:
            return 6.0
        sx, sy = arm["start"]
        ex, ey = arm["end"]
        dx = abs(float(ex) - float(sx)) * self.aw
        dy = max(1.0, (float(ey) - float(sy)) * self.ah)
        abduction_deg = math.degrees(math.atan2(dx, dy))
        # Target natural resting abduction ~22 deg from vertical, capped at 14 deg tuck to avoid self-overlap
        return max(0.0, min(14.0, abduction_deg - 22.0))

    def _has_clean_arm_gap(self) -> bool:
        """Check whether the near arm/forearm/hand has a transparent air gap from the torso/skirt.

        If the arm pixels touch the skirt/torso directly, single-layer geodesic skinning will
        pull skirt pixels outward when lifting the arm; in that case we clamp arm rotation safely.
        """
        bones = self.rig.get("bones") or {}
        arm = bones.get("arm")
        forearm = bones.get("forearm")
        body = bones.get("body")
        if not arm or not forearm or not body:
            return False
        alpha = np.asarray(self.base_flat.getchannel("A"), dtype=np.uint8)
        h, w = alpha.shape
        body_cx = float(body["start"][0]) * w
        # Sample 5 rows along the lower forearm & wrist (below shoulder/long-hair zone)
        e_x, e_y = float(arm["end"][0]) * w, float(arm["end"][1]) * h
        w_x, w_y = float(forearm["end"][0]) * w, float(forearm["end"][1]) * h
        checks = [
            (e_x + frac * (w_x - e_x), e_y + frac * (w_y - e_y))
            for frac in (0.45, 0.65, 0.85, 1.0)
        ] + [(w_x, min(h - 1.0, w_y + h * 0.025))]
        clear_rows = 0
        for ax, ay in checks:
            yi = int(max(0, min(h - 1, round(ay))))
            x0 = int(max(0, min(w - 1, round(min(body_cx, ax)))))
            x1 = int(max(0, min(w - 1, round(max(body_cx, ax)))))
            if x1 - x0 < 12:
                continue
            row = alpha[yi, x0:x1]
            # Need at least 5 transparent pixels separating torso/skirt from forearm/hand
            if int(np.sum(row < 40)) >= 5:
                clear_rows += 1
        return clear_rows >= 2

    def render_shot_frames(
        self,
        out_dir: Path,
        *,
        duration: float,
        fps: int,
        speech_drive: list[dict[str, float]],
        anchors: dict[str, float] | None = None,
        shot_index: int = 0,
        direction: dict | None = None,
    ) -> dict[str, Any]:
        """Pre-render 24fps articulated transparent RGBA frames for a single shot."""
        out_dir.mkdir(parents=True, exist_ok=True)
        n_frames = max(1, int(round(duration * fps)))
        bones = self.rig.get("bones") or {}
        beats = direction["beats"] if direction else self._compute_gesture_beats(duration, anchors)

        # Rotate natural presenter styles across shots so each shot feels alive and purposeful
        styles = ("wave_present", "point_at", "open_present", "nod_present")
        style = direction["style"] if direction else styles[shot_index % len(styles)]

        # Adaptive arm tuck & air-gap safety check
        has_arm_gap = self._has_clean_arm_gap()
        rest_arm_tuck = self._compute_rest_arm_tuck() if has_arm_gap else 0.0
        pos = np.array([float(self.pad_x), float(self.pad_top)], dtype=float)

        # Pre-render subtle grounded shadow ellipse once
        shadow_layer = Image.new("RGBA", (self.canvas_w, self.canvas_h), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(shadow_layer, "RGBA")
        foot_y = self.pad_top + self.ah - 4
        cx = self.canvas_w * 0.5
        srx = max(36.0, self.aw * 0.36)
        sry = max(8.0, srx * 0.18)
        sdraw.ellipse((cx - srx, foot_y - sry, cx + srx, foot_y + sry), fill=(18, 22, 32, 68))
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=5.0))

        for f in range(n_frames):
            t = f / fps
            item = speech_drive[min(f, len(speech_drive) - 1)] if speech_drive else {"o": 0.0, "w": 1.0}
            open_v = float(item.get("o", 0.0))
            wide_v = float(item.get("w", 1.0))
            viseme = _speech_to_viseme(open_v, wide_v)
            speaking = 1.0 if viseme != "rest" else 0.0

            blink_phase = (t + 0.85 + shot_index * 0.4) % 3.15
            blink = blink_phase < 0.14

            self.actor.flat = self._get_face_variant(blink, viseme)

            breath = math.sin(2.0 * math.pi * 0.38 * t)
            # Combine multi-beat gesture envelopes (prepare 0.32s -> hold 1.35s -> return 0.45s)
            cue_env = 0.0
            wave_env = 0.0
            for b_idx, bt in enumerate(beats):
                env = _ease_smooth(t, bt - 0.32, bt + 0.06) * (
                    1.0 - _ease_smooth(t, bt + 1.25, bt + 1.75)
                )
                cue_env = max(cue_env, env)
                if b_idx == 0 and style == "wave_present":
                    wave_env = max(wave_env, env)

            # Gentle speaking emphasis micro-motion
            speak_nod = speaking * math.sin(2.0 * math.pi * 1.65 * t)
            wave_osc = math.sin(2.0 * math.pi * 2.4 * t) * wave_env

            offsets: dict[str, float] = {}
            if has_arm_gap:
                if "body" in bones:
                    offsets["body"] = 2.2 * cue_env + 0.85 * breath
                if "head" in bones:
                    offsets["head"] = -3.4 * cue_env + 1.5 * breath + 2.4 * speak_nod
                # Asymmetric presenter gestures: avoid symmetric two-arm T-pose!
                # Inner arm (arm_far) gestures toward the visual content while outer arm (arm) stays relaxed.
                if "arm_far" in bones:
                    if style == "wave_present" and wave_env > 0.01:
                        offsets["arm_far"] = -rest_arm_tuck * (1.0 - cue_env) + 22.0 * cue_env - 6.0 * wave_osc
                    elif style == "point_at":
                        offsets["arm_far"] = -rest_arm_tuck * (1.0 - cue_env) + 24.0 * cue_env - 1.2 * breath
                    elif style == "open_present":
                        offsets["arm_far"] = -rest_arm_tuck * (1.0 - cue_env) + 18.0 * cue_env - 1.2 * breath
                    else:
                        offsets["arm_far"] = -rest_arm_tuck * (1.0 - cue_env) + 15.0 * cue_env - 1.2 * breath
                if "forearm_far" in bones:
                    if style == "wave_present" and wave_env > 0.01:
                        offsets["forearm_far"] = 12.0 * cue_env - 8.0 * wave_osc
                    else:
                        offsets["forearm_far"] = 10.0 * cue_env + 3.0 * speaking * math.sin(2.0 * math.pi * 1.9 * t) * cue_env
                if "arm" in bones:
                    if style == "open_present":
                        offsets["arm"] = rest_arm_tuck * (1.0 - 0.5 * cue_env) - 8.0 * cue_env + 1.4 * breath
                    else:
                        # Keep outer arm relaxed downward at side (natural asymmetric presenter stance)
                        offsets["arm"] = rest_arm_tuck + 1.6 * breath
                if "forearm" in bones:
                    offsets["forearm"] = -6.0 * cue_env if style == "open_present" else 2.0 * breath
                if "hand" in bones:
                    offsets["hand"] = -4.0 * cue_env if style == "open_present" else 0.0
            else:
                # Zero-tear fallback when arms touch the skirt/torso: expressive head nod + torso lean + subtle shoulder breath
                if "body" in bones:
                    offsets["body"] = 3.2 * cue_env + 1.1 * breath
                if "head" in bones:
                    offsets["head"] = -4.2 * cue_env + 1.8 * breath + 2.8 * speak_nod
                if "arm" in bones:
                    offsets["arm"] = -2.5 * cue_env + 1.0 * breath
                if "arm_far" in bones:
                    offsets["arm_far"] = 2.0 * cue_env - 1.0 * breath

            canvas = shadow_layer.copy()
            self.actor.draw(canvas, pos, 1.0, 0.0, 0.0, 0.0, offsets=offsets)
            canvas.save(out_dir / f"f_{f:04d}.png", compress_level=1)

        return {
            "dir": str(out_dir.resolve()),
            "n_frames": n_frames,
            "fps": fps,
            "style": style,
            "method": self.fit_report.get("method", "dwpose-133"),
            "pad_left_frac": round(self.pad_x / self.aw, 5),
            "pad_top_frac": round(self.pad_top / self.ah, 5),
            "pad_w_frac": round(self.canvas_w / self.aw, 5),
            "pad_h_frac": round(self.canvas_h / self.ah, 5),
        }
