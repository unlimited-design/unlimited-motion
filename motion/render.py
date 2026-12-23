from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
import random
import subprocess
from motion.settings import render_env
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .actor import STATIC, Actor
from .foley import synth_foley_score
from unlimited_motion.io import local, raster, read_json, svg_tree, viewbox
from .locomotion import Locomotion, leg_length
from .physics import simulate_springs
from .rig import mapped, poses
from .runtime import ffmpeg_executable
from .score import Score, asset_path

W, H = 960, 540
PIVOT = np.array([480., 395.])
FORMATS = ("mp4", "gif", "webp", "webm")


def smooth(u):
    u = min(1, max(0, u))
    return u * u * (3 - 2 * u)


def _parse_shadow_rgb(value, default=(54, 46, 40)):
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return tuple(int(np.clip(round(float(c)), 0, 255)) for c in value[:3])
    if isinstance(value, str):
        hx = value.strip().lstrip("#")
        if len(hx) == 6:
            try:
                return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            except ValueError:
                return default
    return default


def synth(path, duration, beacon):
    rate = 24000
    t = np.arange(round(duration * rate)) / rate
    # An original three-note motif, a quiet drone and a bell at the instrument.
    y = .018 * np.sin(2 * np.pi * 73.416 * t) * (1 + .2 * np.sin(.8 * t))
    for i, start in enumerate(np.arange(.4, duration, 1.38)):
        dt = t - start
        f = [293.665, 440, 391.995, 329.628, 220, 293.665][i % 6]
        env = np.where(dt > 0, (1 - np.exp(-np.maximum(dt, 0) * 32)) * np.exp(-np.maximum(dt, 0) * 1.4), 0)
        y += .072 * env * (np.sin(2 * np.pi * f * dt) + .26 * np.sin(2 * np.pi * f * 2 * dt))
    if beacon:
        dt = np.maximum(0, t - beacon["time"])
        y += .13 * (1 - np.exp(-dt * 55)) * np.exp(-dt * 1.3) * (np.sin(2 * np.pi * 880 * dt) + .26 * np.sin(2 * np.pi * 1320 * dt))
    y *= np.clip(t / .3, 0, 1) * np.clip((duration - t) / .7, 0, 1)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes((y * 32767).astype("<i2").tobytes())


class Stage:
    def __init__(self, directory, size=None, check=False, transparent=False):
        directory = Path(directory)
        self.directory = directory
        self.spec = read_json(directory / "take.json")
        self.score = Score(self.spec)
        self.check = check
        self.transparent = bool(transparent or self.spec.get("transparent_bg", False))
        self.size = size or (self.spec["width"], self.spec["height"])
        self.r = self.size[1] / H
        self.viewport_x = (W - self.size[0] / self.r) / 2
        self.layers = []
        self.actor_height = self.spec["actor_height"]
        matte = directory / "matte.png"
        weights_dir = directory / "weights"
        weights = weights_dir if weights_dir.is_dir() else None
        # Surface resolution follows the largest projected size used by this render.
        # Cutout-FK actors get 1.5x height oversampling so rotated vector parts stay razor-crisp.
        max_zoom = max(self.score.curves["zoom"][0])
        rig_data = read_json(directory / "rig.json")
        if self.spec.get("walk_profile"):
            rig_data["walk_profile"] = self.spec["walk_profile"]
            soles = [point[1] for bone in rig_data["bones"].values() for point in bone.get("sole", ())]
            if soles and rig_data.get("facing") == "side":
                self.spec["foot_anchor"] = max(soles)

        layers_dir = directory / "actor-layers"
        raster_actor = directory / "actor.png"
        svg_bytes = None
        is_cutout = layers_dir.is_dir()
        if not is_cutout and not raster_actor.is_file():
            svg_bytes = (directory / "actor.svg").read_bytes()
            nodes = [e for e in svg_tree(svg_bytes) if local(e.tag) not in STATIC]
            is_cutout = bool(nodes) and all(e.get("data-bone") for e in nodes)
        oversample = 1.5 if is_cutout else 1.35
        height = math.ceil(max(200 if check else self.actor_height * max_zoom, 1) * self.r * oversample)

        if self.spec.get("seated_profile"):
            from .seated import FrontPawsActor, SeatedActor
            profile = self.spec["seated_profile"]
            actor_class = FrontPawsActor if profile.get("surface") == "actor.svg" else SeatedActor
            self.actor = actor_class(directory, rig_data, height, profile)
        elif layers_dir.is_dir():
            self.actor = Actor(None, rig_data, height, layers_dir=layers_dir, weights_dir=weights)
        elif raster_actor.is_file():
            self.actor = Actor(
                None, rig_data, height, matte=matte if matte.exists() else None,
                raster_path=raster_actor, weights_dir=weights,
            )
        else:
            self.actor = Actor(
                svg_bytes, rig_data, height,
                matte=matte if matte.exists() else None, weights_dir=weights,
            )

        if "locomotion" in self.spec:
            rig = self.actor.rig
            if (rig.get("kind") != "human" or rig.get("facing") != "side"
                    or not all("sole" in rig["bones"].get(leg + "_foot", {}) for leg in ("hind", "fore"))):
                raise ValueError("Captured locomotion needs a side human rig with heel and toe markers")
            clip = Locomotion(self.spec["locomotion"])
            self.spec["foot_anchor"] = max(
                marker[1] for leg in ("hind", "fore") for marker in rig["bones"][leg + "_foot"]["sole"]
            )
            self.score.locomotion = clip
            forward = rig.get("profile_forward", 1) * (-1 if self.score.flip_at(0) else 1)
            self.score.locomotion_scale = forward * leg_length(rig, self.actor.size) * self.actor_height / self.actor.size[1]
            rig["_locomotion"] = clip

        known_bones = set(self.actor.rig["bones"])
        missing = set(self.score.channels) - known_bones
        missing.update(set(self.score.scale_channels) - known_bones)
        for bones, _, _, _, _ in self.score.clearances:
            missing.update(set(bones) - known_bones)
        if missing:
            raise ValueError(f"Unknown bone tracks: {sorted(missing)}")

        self.springs = simulate_springs(self.actor.rig, self.score, self.actor.size, self.actor_height)

        if not check:
            for layer in self.spec.get("layers", []):
                if self.transparent and not layer.get("keep_alpha"):
                    continue
                src_path = asset_path(layer["asset"], directory)
                scale = self.r * max_zoom
                if src_path.suffix.lower() == ".svg":
                    src = src_path.read_bytes()
                    vb = viewbox(svg_tree(src))
                    im = raster(src, max(1, round(vb[2] * scale)), max(1, round(vb[3] * scale)))
                else:
                    with Image.open(src_path) as rim:
                        rgba = rim.convert("RGBA")
                        tw = max(1, round(rgba.width * scale))
                        th = max(1, round(rgba.height * scale))
                        im = rgba.resize((tw, th), Image.Resampling.LANCZOS)
                box = im.getbbox()
                if box:
                    tile = im.crop(box)
                    opaque = tile.getchannel("A").getextrema()[0] == 255
                    if opaque:
                        tile = tile.convert("RGB")
                    self.layers.append((layer, tile, scale, np.array(box[:2]), opaque))
        rng = random.Random(self.spec.get("seed", 0))
        self.motes = (
            [(rng.uniform(-50, 1800), rng.uniform(185, 424), rng.uniform(.6, 1.7), rng.uniform(0, 6.28)) for _ in range(65)]
            if (self.spec.get("motes", True) and not self.transparent)
            else []
        )
        self.shutter_angle = float(self.spec.get("shutter_angle", 0.0))
        self.vignette = float(self.spec.get("vignette", 0.0))
        self._vignette_mask = None
        if self.vignette > 0.0 and not self.transparent and not check:
            w, h = self.size
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx / max(1, w - 1) - 0.5) * 2.0
            ny = (yy / max(1, h - 1) - 0.5) * 2.0
            r2 = nx * nx + ny * ny
            atten = np.clip(1.0 - self.vignette * np.clip((r2 - 0.35) / 1.4, 0.0, 1.0), 0.35, 1.0)
            self._vignette_mask = atten[:, :, None]

    def _shake_offset(self, t, amplitude):
        if amplitude <= 0.0:
            return 0.0, 0.0
        seed = float(self.spec.get("seed", 0))
        sx = amplitude * (0.65 * math.sin(43.0 * t + seed) + 0.35 * math.cos(71.0 * t + 2.1 * seed))
        sy = amplitude * (0.65 * math.cos(37.0 * t + 1.3 * seed) + 0.35 * math.sin(67.0 * t + 0.7 * seed))
        return sx, sy

    def plate(self, canvas, item, camera, camera_y, zoom):
        layer, im, s, origin, opaque = item
        # The studio plate covers exactly the stage height. Keep it screen-fixed
        # when the camera pulls back so the clear color never shows at the edges.
        if layer.get("asset", "").endswith(("studio-plate.svg", "/dark.svg")) or layer.get("asset") == "dark.svg":
            camera = camera_y = 0
            zoom = max(1.005, zoom)
        # Invert a single camera in world coordinates; depth affects translation only.
        offset = PIVOT * (1 - 1 / zoom) + np.array([camera * layer["depth"] + self.viewport_x / zoom, camera_y * layer["depth"]])
        ratio = s / (self.r * zoom)
        # Transform only the visible extent. Most layers are short horizontal strips.
        shift = offset * s - origin
        lo = np.maximum(0, np.ceil(-shift / ratio)).astype(int)
        hi = np.minimum(self.size, np.floor((np.array(im.size) - shift) / ratio)).astype(int)
        if np.any(hi <= lo):
            return
        start = lo * ratio + shift
        art = im.transform(tuple(hi - lo), Image.Transform.AFFINE, (ratio, 0, start[0], 0, ratio, start[1]), Image.Resampling.BILINEAR)
        if opaque and not self.transparent:
            canvas.paste(art, tuple(lo))
        else:
            canvas.alpha_composite(art.convert("RGBA") if art.mode != "RGBA" else art, tuple(lo))

    def frame(self, t):
        spec = self.spec
        q = self.score.at(t)
        travel = (q["x"] - spec["score"][0]["x"]) / self.actor_height
        if self.check:
            return self.proof(t, q, travel)
        z = q["zoom"]
        sx, sy = self._shake_offset(t, q["shake"])
        cam_x = q["camera"] + sx
        cam_y = q["camera_y"] + sy

        bg = (0, 0, 0, 0) if self.transparent else "#80a2a5"
        canvas = Image.new("RGBA", self.size, bg)
        for item in self.layers:
            if not item[0].get("front"):
                self.plate(canvas, item, cam_x, cam_y, z)

        def screen(x, y):
            return (PIVOT + (np.array([x - cam_x, y - cam_y]) - PIVOT) * z - [self.viewport_x, 0]) * self.r

        pen = ImageDraw.Draw(canvas)
        g = screen(q["x"], spec["ground"])
        angles = self.score.angles(t)
        wrist = self.score.wrist_at(t)
        scales = self.score.scales_at(t)
        asx, asy = self.score.actor_scale_at(t)
        swaps = self.score.swaps_at(t)
        flip_x = self.score.flip_at(t)
        spring_offsets = self.springs.at(t)
        scale = self.actor_height * z * self.r / self.actor.size[1]
        pos = g - np.array([self.actor.size[0] * .5, self.actor.size[1] * spec["foot_anchor"]]) * scale - [0, q["lift"] * self.r * z]
        if spec.get("ground_shadow", True) and not self.transparent:
            foot_xs = self._posed_foot_xs(
                pos, scale, travel, t, q["gesture"],
                offsets=angles, wrist=wrist, scales=scales,
                flip_x=flip_x, spring_offsets=spring_offsets, airborne=q["lift"] / self.actor_height, settle=q["settle"],
            )
            if foot_xs and abs(asx - 1.0) > 1e-4:
                foot_xs = [float(g[0]) + (fx - float(g[0])) * asx for fx in foot_xs]
            self._draw_contact_shadow(canvas, g, q["lift"], z, foot_xs=foot_xs)
        for x, y, r, p in self.motes:
            px, py = screen(x + 9 * math.sin(.8 * t + p), y + 5 * math.cos(t * .7 + p))
            if 0 < px < self.size[0] and 0 < py < self.size[1]:
                rr = r * self.r * (.75 + .25 * math.sin(1.7 * t + p))
                pen.ellipse((px - rr, py - rr, px + rr, py + rr), fill="#ffe3a3")
        beacon = spec.get("beacon")
        if beacon:
            self.signal(canvas, screen(beacon["x"], beacon["y"]), smooth((t - beacon["time"]) / beacon["rise"]), t, z)
        if abs(asx - 1.0) > 1e-4 or abs(asy - 1.0) > 1e-4:
            actor_buf = Image.new("RGBA", self.size, (0, 0, 0, 0))
            self.actor.draw(
                actor_buf, pos, scale, travel, t, q["gesture"],
                offsets=angles,
                wrist=wrist,
                clearances=self.score.clearances,
                scales=scales,
                swaps=swaps,
                flip_x=flip_x,
                spring_offsets=spring_offsets, airborne=q["lift"] / self.actor_height, settle=q["settle"],
            )
            air_blend = smooth(q["lift"] / 12.0)
            ax = float(g[0])
            ay = float(g[1]) - (q["lift"] + self.actor_height * 0.48 * air_blend) * self.r * z
            inv_sx, inv_sy = 1.0 / asx, 1.0 / asy
            actor_buf = actor_buf.transform(
                self.size,
                Image.Transform.AFFINE,
                (inv_sx, 0.0, ax * (1.0 - inv_sx), 0.0, inv_sy, ay * (1.0 - inv_sy)),
                Image.Resampling.BICUBIC,
            )
            canvas.alpha_composite(actor_buf)
        else:
            self.actor.draw(
                canvas, pos, scale, travel, t, q["gesture"],
                offsets=angles,
                wrist=wrist,
                clearances=self.score.clearances,
                scales=scales,
                swaps=swaps,
                flip_x=flip_x,
                spring_offsets=spring_offsets, airborne=q["lift"] / self.actor_height, settle=q["settle"],
            )
        sparkles = q.get("sparkles", 0.0)
        if sparkles > 0.05:
            self._draw_cheer_sparkles(canvas, g, q["lift"], z, sparkles, t)
        for item in self.layers:
            if item[0].get("front"):
                self.plate(canvas, item, cam_x, cam_y, z)

        roll = q["camera_roll"]
        if abs(roll) > 1e-4:
            canvas = canvas.rotate(-roll, resample=Image.Resampling.BICUBIC, fillcolor=bg)
        if self.transparent:
            return canvas
        rgb = canvas.convert("RGB")
        if self._vignette_mask is not None:
            arr = np.asarray(rgb, dtype=np.float32) * self._vignette_mask
            return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        return rgb

    def frame_with_shutter(self, t, fps):
        """Render frame with optional OneTake-style linear-light shutter motion blur.
        Automatically skips multi-sampling on calm holds so renders stay fast.
        """
        if self.check or self.shutter_angle <= 0.0 or fps <= 0:
            return self.frame(t)
        window = (self.shutter_angle / 360.0) / float(fps)
        t0 = max(0.0, t - window * 0.5)
        t1 = min(self.score.duration, t + window * 0.5)
        if t1 - t0 < 1e-4:
            return self.frame(t)
        q0, q1 = self.score.at(t0), self.score.at(t1)
        # Measure motion speed across the shutter window; skip blur during holds!
        delta_px = math.hypot(q1["x"] - q0["x"], q1["lift"] - q0["lift"]) + math.hypot(q1["camera"] - q0["camera"], q1["camera_y"] - q0["camera_y"])
        delta_zoom = abs(q1["zoom"] - q0["zoom"]) * 300.0
        a0, a1 = self.score.angles(t0), self.score.angles(t1)
        delta_ang = max((abs(a1.get(k, 0.0) - a0.get(k, 0.0)) for k in set(a0) | set(a1)), default=0.0)
        if delta_px < 2.2 and delta_zoom < 2.0 and delta_ang < 2.2:
            return self.frame(t)
        sub_n = 5 if delta_px > 18.0 else 3
        ts = np.linspace(t0, t1, sub_n)
        acc = None
        for st in ts:
            im = self.frame(float(st))
            arr = np.asarray(im, dtype=np.float32) / 255.0
            # Average RGB in linear light (gamma 2.2) so bright highlights streak naturally
            if im.mode == "RGBA":
                lin = np.empty_like(arr)
                lin[:, :, :3] = np.power(np.clip(arr[:, :, :3], 0.0, 1.0), 2.2)
                lin[:, :, 3] = arr[:, :, 3]
            else:
                lin = np.power(np.clip(arr, 0.0, 1.0), 2.2)
            acc = lin if acc is None else acc + lin
        acc /= float(sub_n)
        if self.transparent:
            out = np.empty_like(acc)
            out[:, :, :3] = np.power(np.clip(acc[:, :, :3], 0.0, 1.0), 1.0 / 2.2)
            out[:, :, 3] = acc[:, :, 3]
            return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), "RGBA")
        out = np.power(np.clip(acc, 0.0, 1.0), 1.0 / 2.2)
        return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), "RGB")

    def _posed_foot_xs(self, pos, scale, travel, t, gesture, *, offsets=None, wrist=None, scales=None, flip_x=False, spring_offsets=None, airborne=0.0, settle=0.0):
        """Project posed left/right foot end-joints into screen X coordinates for dual-foot contact occlusion."""
        if self.spec.get("seated_profile"):
            paws = self.spec["seated_profile"].get("front_paws", (.24, .45))
            return [float(pos[0]+x*self.actor.size[0]*scale) for x in paws]
        bones = self.actor.rig["bones"]
        foot_bones = []
        for primary, fallback in (("hind_shin", "hind"), ("fore_shin", "fore")):
            if primary in bones:
                foot_bones.append(primary)
            elif fallback in bones:
                foot_bones.append(fallback)
        if not foot_bones:
            return None
        eff_travel = -travel if flip_x else travel
        mats, pins = poses(
            self.actor.rig, self.actor.size, eff_travel, t, gesture,
            offsets=offsets, wrist=wrist, scales=scales, spring_offsets=spring_offsets, airborne=airborne, settle=settle,
        )
        w = float(self.actor.size[0])
        xs = []
        for name in foot_bones:
            pt = mapped(mats[name], pins[name][1])
            px = (w - float(pt[0])) if flip_x else float(pt[0])
            xs.append(px * scale + float(pos[0]))
        return xs

    def _draw_contact_shadow(self, canvas, center, lift, zoom, foot_xs=None):
        """Composite a grounded 3-stage Gaussian-blurred dual-foot physics shadow."""
        gx, gy = float(center[0]), float(center[1])
        lift_f = max(0.0, float(lift))
        r_col, g_col, b_col = _parse_shadow_rgb(self.spec.get("shadow_tint"))
        light_dx = 0.0

        # Layer 1: wide silky studio ambient floor shadow (softens, widens, and fades on jump)
        prox_wide = math.exp(-lift_f / 58.0)
        spread = 1.0 + 0.34 * (1.0 - prox_wide)
        rx_wide = max(8.0, self.actor_height * 0.36 * zoom * self.r) * spread
        ry_wide = max(3.0, 7.2 * zoom * self.r) * spread
        blur_wide = max(3.5, (8.5 + 0.14 * lift_f) * zoom * self.r)
        a_wide = int(round(36 * prox_wide))

        # Layer 2: medium soft per-foot cast shadow tucked snugly under the soles
        prox_mid = math.exp(-lift_f / 26.0)
        rx_mid = max(6.0, self.actor_height * 0.115 * zoom * self.r)
        ry_mid = max(2.2, 4.4 * zoom * self.r)
        blur_mid = max(2.2, 3.6 * zoom * self.r)
        mid_dy = -1.2 * zoom * self.r
        a_mid = int(round(56 * prox_mid))

        # Layer 3: crisp tight shoe-sole contact occlusion strip (tucked cleanly under curved rubber soles)
        prox_core = math.exp(-lift_f / 10.0)
        rx_core = max(4.5, self.actor_height * 0.095 * zoom * self.r)
        ry_core = max(1.6, 3.0 * zoom * self.r)
        blur_core = max(1.0, 1.6 * zoom * self.r)
        core_dy = -2.2 * zoom * self.r
        a_core = int(round(108 * prox_core))
        if a_wide <= 0 and a_mid <= 0 and a_core <= 0:
            return

        valid_feet = [float(x) for x in (foot_xs or ()) if math.isfinite(x)]
        use_dual = len(valid_feet) >= 2 and abs(valid_feet[0] - valid_feet[1]) >= 12.0 * zoom * self.r
        if use_dual:
            max_rx = max(rx_wide, max(abs(fx - gx) + max(rx_mid, rx_core) for fx in valid_feet[:2]))
        else:
            max_rx = max(rx_wide, rx_mid, rx_core)
        max_ry = max(ry_wide, ry_mid + abs(mid_dy), ry_core + abs(core_dy))
        max_blur = max(blur_wide, blur_mid, blur_core)

        pad_x = int(math.ceil(abs(light_dx) + max_rx + max_blur * 3.0 + 8))
        pad_y = int(math.ceil(max_ry + max_blur * 3.0 + 8))
        pw, ph = max(2, pad_x * 2), max(2, pad_y * 2)
        ox = int(math.floor(gx)) - pad_x
        oy = int(math.floor(gy)) - pad_y
        if ox + pw <= 0 or oy + ph <= 0 or ox >= self.size[0] or oy >= self.size[1]:
            return

        cx, cy = gx - ox, gy - oy
        soft = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        if a_wide > 0:
            wcx = cx + light_dx
            ImageDraw.Draw(soft).ellipse(
                (wcx - rx_wide, cy - ry_wide, wcx + rx_wide, cy + ry_wide),
                fill=(r_col, g_col, b_col, a_wide),
            )
            soft = soft.filter(ImageFilter.GaussianBlur(radius=blur_wide))

        if a_mid > 0:
            mid = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            md = ImageDraw.Draw(mid)
            mcy = cy + mid_dy
            if use_dual:
                for fx in valid_feet[:2]:
                    mcx = (fx - ox) + 0.5 * light_dx
                    md.ellipse(
                        (mcx - rx_mid, mcy - ry_mid, mcx + rx_mid, mcy + ry_mid),
                        fill=(r_col, g_col, b_col, a_mid),
                    )
            else:
                rx_single_mid = max(rx_mid, rx_wide * 0.55)
                mcx = cx + 0.5 * light_dx
                md.ellipse(
                    (mcx - rx_single_mid, mcy - ry_mid, mcx + rx_single_mid, mcy + ry_mid),
                    fill=(r_col, g_col, b_col, a_mid),
                )
            mid = mid.filter(ImageFilter.GaussianBlur(radius=blur_mid))
            soft.alpha_composite(mid)

        if a_core > 0:
            core = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            cd = ImageDraw.Draw(core)
            ccy = cy + core_dy
            if use_dual:
                for fx in valid_feet[:2]:
                    ccx = fx - ox
                    cd.ellipse(
                        (ccx - rx_core, ccy - ry_core, ccx + rx_core, ccy + ry_core),
                        fill=(r_col, g_col, b_col, a_core),
                    )
            else:
                rx_single_core = max(rx_core, rx_wide * 0.42)
                cd.ellipse(
                    (cx - rx_single_core, ccy - ry_core, cx + rx_single_core, ccy + ry_core),
                    fill=(r_col, g_col, b_col, a_core),
                )
            core = core.filter(ImageFilter.GaussianBlur(radius=blur_core))
            soft.alpha_composite(core)

        # Crop to visible canvas bounds after blurring so viewport edges never alter the feather.
        src_x0 = max(0, -ox)
        src_y0 = max(0, -oy)
        src_x1 = min(pw, self.size[0] - ox)
        src_y1 = min(ph, self.size[1] - oy)
        if src_x1 > src_x0 and src_y1 > src_y0:
            canvas.alpha_composite(soft.crop((src_x0, src_y0, src_x1, src_y1)), (ox + src_x0, oy + src_y0))

    def _draw_cheer_sparkles(self, canvas, g, lift, zoom, amount, t):
        """Draw 4 crisp, delicate warm-gold 4-point cartoon stars twinkling near upper shoulders/head."""
        amt = min(1.0, max(0.0, float(amount)))
        if amt <= 0.05:
            return
        unit = self.r * zoom
        ah = self.actor_height * unit
        gx = float(g[0])
        fy = float(g[1]) - float(lift) * unit
        overlay = Image.new("RGBA", self.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        stars = (
            (0.38, -0.92, 9.5, 0.0),
            (-0.34, -0.86, 7.5, 1.4),
            (0.46, -0.70, 6.0, 2.7),
            (-0.22, -1.01, 5.2, 4.1),
        )
        for dx_f, dy_f, base_r, phase in stars:
            twinkle = 0.68 + 0.32 * math.sin(6.5 * t + phase)
            float_y = -6.0 * unit * (0.5 + 0.5 * math.sin(2.4 * t + phase))
            cx = gx + dx_f * ah
            cy = fy + dy_f * ah + float_y
            rad = base_r * unit * (0.45 + 0.55 * amt) * twinkle
            if rad < 1.0:
                continue
            inner = rad * 0.24
            pts = [
                (cx, cy - rad), (cx + inner, cy - inner),
                (cx + rad, cy), (cx + inner, cy + inner),
                (cx, cy + rad), (cx - inner, cy + inner),
                (cx - rad, cy), (cx - inner, cy - inner),
            ]
            alpha_outer = int(round(225 * amt * (0.7 + 0.3 * twinkle)))
            draw.polygon(pts, fill=(255, 212, 96, alpha_outer))
            r_in = rad * 0.56
            in_in = r_in * 0.24
            pts_in = [
                (cx, cy - r_in), (cx + in_in, cy - in_in),
                (cx + r_in, cy), (cx + in_in, cy + in_in),
                (cx, cy + r_in), (cx - in_in, cy + in_in),
                (cx - r_in, cy), (cx - in_in, cy - in_in),
            ]
            alpha_inner = int(round(245 * amt * (0.75 + 0.25 * twinkle)))
            draw.polygon(pts_in, fill=(255, 248, 214, alpha_inner))
        canvas.alpha_composite(overlay)

    def signal(self, canvas, center, amount, t, z):
        if amount <= 0:
            return
        s = self.r * z * amount
        x, y = center
        overlay = Image.new("RGBA", self.size)
        draw = ImageDraw.Draw(overlay)
        for rad, alpha in [(41, 18), (29, 25), (19, 35), (12, 65)]:
            r = rad * s
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 210, 112, alpha))
        r = (12 + 2 * math.sin(4 * t)) * s
        draw.polygon([(x, y - r), (x + r * .28, y - r * .23), (x + r * .8, y), (x + r * .28, y + r * .23),
                      (x, y + r), (x - r * .28, y + r * .23), (x - r * .8, y), (x - r * .28, y - r * .23)], fill="#fff0ab")
        for j in range(15):
            phase = (.22 * t + j * .618) % 1
            a = j * 2.4 + t * .2
            px = x + math.cos(a) * (12 + 36 * phase) * s
            py = y + math.sin(a) * (12 + 36 * phase) * s - 20 * s * phase
            d = max(1, 1.4 * self.r)
            draw.ellipse((px - d, py - d, px + d, py + d), fill=(255, 227, 160, int(210 * amount * (1 - phase))))
        canvas.alpha_composite(overlay)

    def proof(self, t, q, travel):
        canvas = Image.new("RGBA", self.size, "#20383e")
        pen = ImageDraw.Draw(canvas)
        r = self.r
        def xy(x, y): return (round(x * r), round(y * r))
        def label(x, y, txt, size, color):
            try:
                font = ImageFont.load_default(size=max(10, round(size * r)))
            except TypeError:
                font = ImageFont.load_default()
            pen.text(xy(x, y), txt, font=font, fill=color)
        pen.rectangle([xy(30, 83), xy(466, 429)], fill="#bdc9b9")
        pen.rectangle([xy(483, 83), xy(930, 429)], fill="#59716f")
        for x in range(32, W, 24):
            for y in range(88, 443, 24):
                if y < 429 and (x < 466 or 483 < x < 930):
                    pen.point(xy(x, y), fill="#92a797" if x < 466 else "#78938a")
        for y in (68, 447):
            pen.line([xy(30, y), xy(930, y)], fill="#496762")
        label(34, 26, "ACTION CHECK", 21, "#f9e5bd")
        label(718, 30, self.actor.mode.upper(), 15, "#89c6ae")
        wrist = self.score.wrist_at(t)
        angles = self.score.angles(t)
        scales = self.score.scales_at(t)
        swaps = self.score.swaps_at(t)
        flip_x = self.score.flip_at(t)
        spring_offsets = self.springs.at(t)
        for x, pins in ((249, False), (702, True)):
            h = min(213, 360 * self.actor.size[1] / self.actor.size[0])
            scale = h * r / self.actor.size[1]
            ground = 365
            y = ground - self.spec["foot_anchor"] * h - q["lift"] * h / self.actor_height
            pen.line([xy(x - 174, ground), xy(x + 174, ground)], fill="#8b9e8c")
            pos = np.array([x * r - self.actor.size[0] * scale * .5, y * r])
            self.actor.draw(
                canvas, pos, scale, travel, t, q["gesture"],
                show_pins=pins, offsets=angles, wrist=wrist,
                clearances=self.score.clearances, scales=scales,
                swaps=swaps, flip_x=flip_x, spring_offsets=spring_offsets,
                airborne=q["lift"] / self.actor_height, settle=q["settle"],
            )
            if pins and wrist is not None:
                gx, gy = pos + np.array(wrist[0]) * self.actor.size * scale
                pen.ellipse((gx - 5 * r, gy - 5 * r, gx + 5 * r, gy + 5 * r), outline="#ffd482", width=max(1, round(2 * r)))
        label(35, 471, "Silhouette", 17, "#f6dfb7")
        label(485, 471, "Joint overlay", 17, "#f6dfb7")
        label(793, 473, f"{t:04.1f} / {self.score.duration:.1f} s", 15, "#a8beac")
        pen.line([xy(30, 519), xy(930, 519)], fill="#506b64", width=2)
        pen.line([xy(30, 519), xy(30 + 900 * t / self.score.duration, 519)], fill="#f0c788", width=3)
        return canvas.convert("RGB")


def ordered_frames(stage, frames, fps):
    # Submitting the entire take would retain unbounded RGB buffers behind a slow encoder.
    # A short ordered queue overlaps independent raster work while preserving time order.
    workers = max(1, min(8, int(os.environ.get("UNLIMITED_MOTION_WORKERS", min(4, os.cpu_count() or 1)))))
    render_fn = (lambda t: stage.frame_with_shutter(t, fps)) if (not stage.check and stage.shutter_angle > 0) else stage.frame
    if workers == 1 or stage.check:
        for i in range(frames):
            yield render_fn(i / fps)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for i in range(frames):
            pending.append(pool.submit(render_fn, i / fps))
            if len(pending) >= workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _prepare_mixed_audio(stage, tmp, duration, include_synth):
    """Build a single mixed WAV matching duration when synth/foley and/or external audio_tracks exist."""
    tracks = list(stage.score.audio_tracks)
    audio_mode = stage.spec.get("audio", "none")
    use_foley = include_synth and audio_mode == "foley"
    use_score = include_synth and audio_mode == "score"
    if not (use_foley or use_score) and not tracks:
        return None
    if (use_foley or use_score) and not tracks:
        wav = tmp / "audio.wav"
        if use_foley:
            synth_foley_score(wav, duration, stage.score, stage.spec.get("beacon"), seed=stage.spec.get("seed", 7))
        else:
            synth(wav, duration, stage.spec.get("beacon"))
        return wav

    ffmpeg = ffmpeg_executable()
    inputs = []
    chains = []
    labels = []

    if use_foley or use_score:
        swav = tmp / "synth.wav"
        if use_foley:
            synth_foley_score(swav, duration, stage.score, stage.spec.get("beacon"), seed=stage.spec.get("seed", 7))
        else:
            synth(swav, duration, stage.spec.get("beacon"))
        inputs += ["-i", str(swav)]
        idx = 0
        chains.append(f"[{idx}:a]atrim=0:{duration:.4f},asetpts=PTS-STARTPTS[a{idx}]")
        labels.append(f"[a{idx}]")
    for track in tracks:
        idx = len(inputs) // 2
        src = asset_path(track["asset"], stage.directory)
        if not src.is_file():
            raise ValueError(f"Audio track not found: {track['asset']}")
        inputs += ["-i", str(src)]
        filters = [f"volume={track['volume']:.4f}"]
        if track["fade_in"] > 0:
            filters.append(f"afade=t=in:st=0:d={track['fade_in']:.4f}")
        if track["fade_out"] > 0:
            fade_start = max(0.0, duration - track["start"] - track["fade_out"])
            filters.append(f"afade=t=out:st={fade_start:.4f}:d={track['fade_out']:.4f}")
        if track["start"] > 0:
            ms = int(round(track["start"] * 1000))
            filters.append(f"adelay={ms}|{ms}")
        filters.append(f"apad=whole_dur={duration:.4f}")
        filters.append(f"atrim=0:{duration:.4f}")
        filters.append("asetpts=PTS-STARTPTS")
        chains.append(f"[{idx}:a]" + ",".join(filters) + f"[a{idx}]")
        labels.append(f"[a{idx}]")

    mixed = tmp / "mixed.wav"
    if len(labels) == 1:
        fc = ";".join(chains)
        out_label = labels[0]
    else:
        fc = ";".join(chains) + f";{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0[aout]"
        out_label = "[aout]"
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *inputs,
         "-filter_complex", fc, "-map", out_label, "-ar", "44100", "-ac", "2", str(mixed)], env=render_env(),
        check=True,
    )
    return mixed


def encode(stage, target, fps, audio=False, fmt="mp4"):
    if fmt not in FORMATS:
        raise ValueError(f"Unsupported export format {fmt!r}. Choose one of {FORMATS}")
    started = time.perf_counter()
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    frames = max(1, round(stage.score.duration * fps))
    duration = frames / fps
    w, h = stage.size
    use_rgba = stage.transparent or fmt == "webm"
    pix_in = "rgba" if use_rgba else "rgb24"

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp = Path(tmp)
        if fmt == "webp":
            out = tmp / "movie.webp"
            rendered = [
                (f if (stage.transparent and f.mode == "RGBA") else f.convert("RGBA" if stage.transparent else "RGB"))
                for f in ordered_frames(stage, frames, fps)
            ]
            frame_ms = max(1, round(1000 / fps))
            rendered[0].save(
                out, format="WEBP", save_all=True, append_images=rendered[1:],
                duration=frame_ms, loop=0, quality=82, method=4,
            )
            out.replace(target)
        else:
            cmd = [
                ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            ]
            mixed_audio = None
            if fmt in ("mp4", "webm"):
                mixed_audio = _prepare_mixed_audio(stage, tmp, duration, include_synth=bool(audio))
                if mixed_audio is not None:
                    cmd += ["-i", str(mixed_audio)]

            out = tmp / f"movie.{fmt}"
            if fmt == "mp4":
                if mixed_audio is not None:
                    cmd += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
                cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
            elif fmt == "gif":
                cmd += [
                    "-vf", "split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
                    "-loop", "0", str(out),
                ]
            elif fmt == "webm":
                if mixed_audio is not None:
                    cmd += ["-c:a", "libopus", "-b:a", "112k", "-shortest"]
                cmd += [
                    "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p" if stage.transparent else "yuv420p",
                    "-b:v", "0", "-crf", "28", "-deadline", "realtime", "-cpu-used", "5", "-auto-alt-ref", "0", str(out),
                ]

            proc = subprocess.Popen(cmd, env=render_env(), stdin=subprocess.PIPE)
            try:
                with proc.stdin:
                    for frame in ordered_frames(stage, frames, fps):
                        if use_rgba and frame.mode != "RGBA":
                            frame = frame.convert("RGBA")
                        elif not use_rgba and frame.mode != "RGB":
                            frame = frame.convert("RGB")
                        proc.stdin.write(frame.tobytes())
                if proc.wait() != 0:
                    raise RuntimeError(f"FFmpeg failed to encode the take as {fmt}")
                out.replace(target)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    return {
        "frames": frames,
        "fps": fps,
        "width": w,
        "height": h,
        "duration": duration,
        "format": fmt,
        "transparent": stage.transparent,
        "encode_render_seconds": round(time.perf_counter() - started, 3),
        "binding": stage.actor.mode,
    }
