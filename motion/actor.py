import copy
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps

from .deform import MaskAwareSkinner
from unlimited_motion.io import local, raster, read_json, svg_tree, viewbox
from .rig import check_rig, mapped, poses
from unlimited_motion.staging import Capsule, require_gap

STATIC = {"defs", "title", "desc", "metadata", "style"}


def isolate_alpha(rgba):
    """Return RGBA image with isolated foreground alpha (flood-filling solid backgrounds if needed)."""
    rgba = rgba.convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] == 255:
        # Flood only the edge-connected background; enclosed white details stay white.
        rgb = rgba.convert("RGB")
        border = ImageOps.expand(rgb, border=1, fill=rgb.getpixel((0, 0)))
        mark = (1, 254, 113)
        ImageDraw.floodfill(border, (0, 0), mark, thresh=35)
        arr = np.asarray(border)[1:-1, 1:-1]
        alpha = Image.fromarray((np.any(arr != mark, axis=-1) * 255).astype("uint8"))
        if not alpha.getbbox() or np.asarray(alpha).mean() > 252:
            raise ValueError("Use an isolated actor on transparency or a flat contrasting background")
        rgba.putalpha(alpha)
    return rgba


def remove_background_rgba(image_or_path):
    """Isolate foreground subject locally (macOS Apple Vision -> BiRefNet-general -> floodfill).

    Preserves native alpha when the input already has meaningful transparency.
    """
    from . import background
    from .rgba_pipeline import matte_subject_birefnet
    from .vectorize import has_meaningful_transparency

    if isinstance(image_or_path, Image.Image):
        rgba = ImageOps.exif_transpose(image_or_path).convert("RGBA")
    else:
        with Image.open(image_or_path) as original:
            rgba = ImageOps.exif_transpose(original).convert("RGBA")
    if has_meaningful_transparency(rgba):
        return rgba, {"backend": "native-alpha"}
    if background.available():
        try:
            matted = background.isolate(rgba.convert("RGB"))
            if matted.getchannel("A").getbbox():
                return matted, {"backend": "apple-vision"}
        except Exception:
            pass
    matted, meta = matte_subject_birefnet(rgba.convert("RGB"), backend="auto")
    if not matted.getchannel("A").getbbox():
        raise ValueError("Background removal produced an empty subject")
    return matted, meta


def prepare_reference(path, square_path, matte_path, *, remove_background=False, cutout_path=None):
    if remove_background:
        rgba, _ = remove_background_rgba(path)
        if cutout_path is not None:
            cutout = Path(cutout_path)
            cutout.parent.mkdir(parents=True, exist_ok=True)
            rgba.save(cutout, "PNG")
    else:
        with Image.open(path) as original:
            rgba = isolate_alpha(ImageOps.exif_transpose(original))
    alpha = rgba.getchannel("A")
    bbox = alpha.getbbox()
    if not bbox:
        raise ValueError("Empty reference")
    # Canonical square plus a matching matte keep the padding off the animated character.
    subject = ImageOps.contain(rgba.crop(bbox), (1920, 1920), Image.Resampling.LANCZOS)
    matte = Image.new("L", (2048, 2048))
    at = ((2048 - subject.width) // 2, (2048 - subject.height) // 2)
    matte.paste(subject.getchannel("A"), at)
    flat = Image.new("RGB", (2048, 2048), "white")
    flat.paste(subject, at, subject.getchannel("A"))
    flat.save(square_path)
    matte.save(matte_path)


def load_layers_manifest(layers_dir):
    layers_dir = Path(layers_dir)
    manifest_path = layers_dir / "layers.json"
    if not manifest_path.is_file():
        raise ValueError("Layered PNG actor directory must contain layers.json")
    manifest = read_json(manifest_path)
    w, h = int(manifest["width"]), int(manifest["height"])
    if w <= 0 or h <= 0 or w > 8 * h or h > 8 * w:
        raise ValueError("Invalid layers.json dimensions")
    items = manifest.get("layers")
    if not items or not isinstance(items, list):
        raise ValueError("layers.json must contain a non-empty layers list")
    return manifest, (w, h), items


def _parse_variant(spec):
    if not spec:
        return None, None
    if ":" not in spec:
        raise ValueError(f"Variant {spec!r} must use 'slot:value' format (e.g. 'eyes:blink')")
    slot, val = spec.split(":", 1)
    if not slot or not val:
        raise ValueError(f"Variant {spec!r} must have non-empty slot and value")
    return slot, val


def _parse_skin_bones(spec, rig_bones):
    if not spec:
        return []
    if isinstance(spec, str):
        bones = [b.strip() for b in spec.split(",") if b.strip()]
    elif isinstance(spec, (list, tuple)):
        bones = [str(b).strip() for b in spec if str(b).strip()]
    else:
        raise ValueError(f"Invalid skin bones specification: {spec!r}")
    bones = list(dict.fromkeys(bones))
    for b in bones:
        if b not in rig_bones:
            raise ValueError(f"Unknown skin bone {b}")
    return bones


def bound_image(data, height, matte):
    root = svg_tree(data)
    x, y, w, h = viewbox(root)
    if matte:
        with Image.open(matte) as im:
            mw, mh = im.size
            box = im.getbbox()
            if not box:
                raise ValueError("Empty actor matte")
            l, t, r, b = box
            x, y, w, h = x + w * l / mw, y + h * t / mh, w * (r - l) / mw, h * (b - t) / mh
            mask = im.convert("L").crop(box)
    else:
        mask = None
    width = max(1, round(height * w / h))
    if width > 8 * height or height > 8 * width:
        raise ValueError("Actor aspect ratio exceeds 8:1. Crop the subject.")
    root.set("viewBox", f"{x} {y} {w} {h}")
    root.set("width", str(width))
    root.set("height", str(height))
    return root, (width, height), mask


def _prune_for_weight_zone(el, target_zone, inherited_zone=None):
    """Return a cloned subtree keeping only drawables tagged with ``target_zone``."""
    own_z = (el.get("data-weight-zone") or "").strip() or inherited_zone
    if local(el.tag) != "g":
        return copy.deepcopy(el) if own_z == target_zone else None
    kept = []
    for child in el:
        sub = _prune_for_weight_zone(child, target_zone, own_z)
        if sub is not None:
            kept.append(sub)
    if not kept:
        return None
    shell = ET.Element(el.tag, dict(el.attrib))
    for sub in kept:
        shell.append(sub)
    return shell


class Actor:
    def _rasterize_weight_zones(self, layer_root, mask):
        top_nodes = [n for n in layer_root if local(n.tag) not in STATIC]
        if not top_nodes:
            return None
        zones = []
        for node in top_nodes:
            for desc in node.iter():
                z = (desc.get("data-weight-zone") or "").strip()
                if z and z not in zones:
                    zones.append(z)
        if not zones:
            return None
        static_children = [c for c in layer_root if local(c.tag) in STATIC]
        mask_resized = mask.resize(self.size) if mask is not None else None
        zone_masks = {}
        for z in zones:
            z_svg = ET.Element(layer_root.tag, dict(layer_root.attrib))
            for st in static_children:
                z_svg.append(copy.deepcopy(st))
            has_any = False
            for node in top_nodes:
                pruned = _prune_for_weight_zone(node, z)
                if pruned is not None:
                    z_svg.append(pruned)
                    has_any = True
            if not has_any:
                continue
            z_im = raster(ET.tostring(z_svg), *self.size)
            if mask_resized is not None:
                z_im.putalpha(ImageChops.multiply(z_im.getchannel("A"), mask_resized))
            zone_masks[z] = np.asarray(z_im.getchannel("A"), dtype=np.float32) * np.float32(1.0 / 255.0)
        return zone_masks or None

    def _build_layer_entry(self, im, bone, skin_bones, slot, val, weights_dir, zone_masks=None):
        box = im.getbbox()
        if not box:
            return None
        if len(skin_bones) >= 2:
            aw, ah = self.size
            l, u, r, b = box
            padded_box = (max(0, l - 2), max(0, u - 2), min(aw, r + 2), min(ah, b + 2))
            cropped = im.crop(padded_box)
            cropped_zones = None
            if zone_masks:
                l0, u0, r0, b0 = padded_box
                cropped_zones = {k: m[u0:b0, l0:r0] for k, m in zone_masks.items()}
            skinner = MaskAwareSkinner(
                cropped,
                self.rig,
                weights_dir=weights_dir,
                subset_bones=skin_bones,
                origin=(padded_box[0], padded_box[1]),
                actor_size=self.size,
                zone_masks=cropped_zones,
            )
            return (bone, skinner, padded_box, slot, val)
        return (bone, im.crop(box), box, slot, val)

    def __init__(self, data, rig, height, matte=None, *, raster_path=None, layers_dir=None, weights_dir=None):
        check_rig(rig)
        self.rig = rig
        self.groups = []
        self.hand_bases = {}
        self.head_depths = []
        self.head_pivot = None
        self.head_extent = None
        self.default_variants = {}
        self.skinner = None

        if layers_dir is not None:
            layers_dir = Path(layers_dir)
            _, (lw, lh), items = load_layers_manifest(layers_dir)
            width = max(1, round(height * lw / lh))
            self.size = (width, height)
            for entry in items:
                skin_bones = _parse_skin_bones(entry.get("bones"), rig["bones"])
                bone = entry.get("bone") or (skin_bones[0] if skin_bones else None)
                if bone not in rig["bones"]:
                    raise ValueError(f"Unknown layer bone {bone}")
                slot, val = _parse_variant(entry.get("variant"))
                if slot and slot not in self.default_variants:
                    self.default_variants[slot] = val
                with Image.open(layers_dir / entry["file"]) as im:
                    rgba = im.convert("RGBA").resize(self.size, Image.Resampling.LANCZOS)
                group = self._build_layer_entry(rgba, bone, skin_bones, slot, val, weights_dir)
                if group is not None:
                    self.groups.append(group)
                    self.head_depths.append(float(entry.get("head_depth", 0.0)))
            self.mode = "cutout-fk"
            return

        self.back_hair_tile = None
        self.back_hair_box = None
        if raster_path is not None:
            with Image.open(raster_path) as im:
                rgba = im.convert("RGBA")
                rw, rh = rgba.size
                if rw > 8 * rh or rh > 8 * rw:
                    raise ValueError("Actor aspect ratio exceeds 8:1. Crop the subject.")
                width = max(1, round(height * rw / rh))
                self.size = (width, height)
                self.flat = rgba.resize(self.size, Image.Resampling.LANCZOS)
            if matte is not None:
                with Image.open(matte) as m:
                    self.flat.putalpha(
                        ImageChops.multiply(self.flat.getchannel("A"), m.convert("L").resize(self.size, Image.Resampling.LANCZOS))
                    )
            self.mode = "weighted-mesh"
            self.skinner = MaskAwareSkinner(self.flat, rig, weights_dir=weights_dir)
            self.pad = self.skinner.pad
            return

        root, self.size, mask = bound_image(data, height, matte)
        if root.get("data-default-hand"):
            self.default_variants["hand"] = root.get("data-default-hand")
        for attr in ("data-head-pivot", "data-head-size"):
            raw = root.get(attr)
            if raw:
                values = np.asarray([float(v) for v in raw.split(",")], dtype=float)
                if values.shape != (2,) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {attr}")
                if attr == "data-head-pivot":
                    self.head_pivot = values * self.size
                else:
                    self.head_extent = values * self.size
        nodes = [e for e in root if local(e.tag) not in STATIC]
        if nodes and all(e.get("data-bone") or e.get("data-bones") for e in nodes):
            for i, el in enumerate(nodes):
                skin_bones = _parse_skin_bones(el.get("data-bones"), rig["bones"])
                bone = el.get("data-bone") or (skin_bones[0] if skin_bones else None)
                if bone not in rig["bones"]:
                    raise ValueError(f"Unknown SVG data-bone {bone}")
                slot, val = _parse_variant(el.get("data-variant"))
                if slot and slot not in self.default_variants:
                    self.default_variants[slot] = val
                layer = copy.deepcopy(root)
                for j, child in enumerate([n for n in layer if local(n.tag) not in STATIC]):
                    if j != i:
                        layer.remove(child)
                im = raster(ET.tostring(layer), *self.size)
                if mask is not None:
                    im.putalpha(ImageChops.multiply(im.getchannel("A"), mask.resize(self.size)))
                zone_masks = self._rasterize_weight_zones(layer, mask) if len(skin_bones) >= 2 else None
                group = self._build_layer_entry(im, bone, skin_bones, slot, val, weights_dir, zone_masks=zone_masks)
                if group is not None:
                    if el.get("data-hand-replaceable") == "1":
                        alternate = copy.deepcopy(layer)
                        for parent in alternate.iter():
                            for child in list(parent):
                                if child.get("data-hand-remove") == "near":
                                    parent.remove(child)
                                elif child.get("data-hand-left-path") is not None:
                                    child.set("d", child.get("data-hand-left-path"))
                        alt_im = raster(ET.tostring(alternate), *self.size)
                        if mask is not None:
                            alt_im.putalpha(ImageChops.multiply(alt_im.getchannel("A"), mask.resize(self.size)))
                        alt_zones = self._rasterize_weight_zones(alternate, mask) if len(skin_bones) >= 2 else None
                        self.hand_bases[len(self.groups)] = self._build_layer_entry(
                            alt_im, bone, skin_bones, slot, val, weights_dir, zone_masks=alt_zones,
                        )
                    self.groups.append(group)
                    self.head_depths.append(float(el.get("data-head-depth", 0.0)))
            self.mode = "cutout-fk"
        else:
            self.mode = "weighted-mesh"
            # Automatically separate behind-body back-hair group (e.g. <g id="back-hair">)
            # so long hair never clogs the armpit silhouette gap or gets pulled by raised arms.
            back_hair_nodes = []
            if "head" in rig.get("bones", {}):
                for el in nodes:
                    gid = (el.get("id") or "").strip().lower()
                    if re.search(r"(back[-_]?hair|hair[-_]?back|ponytail)", gid):
                        back_hair_nodes.append(el)
                    else:
                        # Only separate hair groups that sit behind torso/limbs in z-order
                        break
            if back_hair_nodes and len(back_hair_nodes) < len(nodes):
                hair_ids = {id(e) for e in back_hair_nodes}
                hair_root = copy.deepcopy(root)
                fg_root = copy.deepcopy(root)
                for src_el, h_el, f_el in zip(
                    [n for n in root if local(n.tag) not in STATIC],
                    [n for n in hair_root if local(n.tag) not in STATIC],
                    [n for n in fg_root if local(n.tag) not in STATIC],
                ):
                    if id(src_el) in hair_ids:
                        fg_root.remove(f_el)
                    else:
                        hair_root.remove(h_el)
                hair_im = raster(ET.tostring(hair_root), *self.size)
                if mask is not None:
                    hair_im.putalpha(
                        ImageChops.multiply(hair_im.getchannel("A"), mask.resize(self.size, Image.Resampling.LANCZOS))
                    )
                hbox = hair_im.getbbox()
                if hbox:
                    self.back_hair_tile = hair_im.crop(hbox)
                    self.back_hair_box = hbox
                self.flat = raster(ET.tostring(fg_root), *self.size)
            else:
                self.flat = raster(ET.tostring(root), *self.size)
            if mask is not None:
                self.flat.putalpha(
                    ImageChops.multiply(self.flat.getchannel("A"), mask.resize(self.size, Image.Resampling.LANCZOS))
                )
            self.skinner = MaskAwareSkinner(self.flat, rig, weights_dir=weights_dir)
            self.pad = self.skinner.pad

    def draw(self, canvas, pos, scale, travel, t, gesture, show_pins=False, offsets=None, wrist=None,
             clearances=(), scales=None, swaps=None, flip_x=False, spring_offsets=None,
             head_yaw=0.0, head_pitch=0.0, head_lag=0.0, foot_targets=None, layer_alpha=None, airborne=0.0, settle=0.0, *, walk_stop=None):
        eff_travel = -travel if flip_x else travel
        mats, pins = poses(
            self.rig, self.size, eff_travel, t, gesture,
            offsets=offsets, wrist=wrist, scales=scales, spring_offsets=spring_offsets,
            foot_targets=foot_targets, airborne=airborne, settle=settle, walk_stop=walk_stop,
        )
        for names, radii, gap, start, stop in clearances:
            if start <= t <= stop:
                pair = []
                for name, radius in zip(names, radii):
                    a, b = pins[name]
                    pair.append(Capsule(mapped(mats[name], a), mapped(mats[name], b), radius * self.size[1]))
                require_gap([pair[0]], [pair[1]], gap * self.size[1],
                            label=" / ".join(names), time=t)

        w = self.size[0]
        flip_mat = np.array([[-1.0, 0.0, float(w)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) if flip_x else None
        active_swaps = {**self.default_variants, **(swaps or {})}
        head_controls = np.asarray([head_yaw, head_pitch, head_lag], dtype=float)
        if not np.isfinite(head_controls).all():
            raise ValueError("Head yaw, pitch and lag must be finite")
        yaw, pitch, lag = np.clip(head_controls, -1.0, 1.0)
        parallax = bool(yaw or pitch or lag) and self.head_pivot is not None and self.head_extent is not None

        if self.mode == "cutout-fk":
            for group_idx, group in enumerate(self.groups):
                if active_swaps.get("hand", "relaxed") != "relaxed" and group_idx in self.hand_bases:
                    group = self.hand_bases[group_idx]
                    if group is None:
                        continue
                bone, tile, (l, u, r, b), slot, val = group
                if slot is not None and active_swaps.get(slot) != val:
                    continue
                layer_mats = mats
                depth = self.head_depths[group_idx]
                if parallax and depth:
                    px, py = self.head_pivot[0], self.head_pivot[1]
                    fw, fh = self.head_extent[0], self.head_extent[1]
                    dx = yaw * fw * 0.075 * depth
                    dy = pitch * fh * 0.055 * depth
                    if 0.5 < depth < 0.9:
                        dx -= lag * fw * 0.018
                    sx = 1.0 - 0.035 * abs(yaw) * max(0.0, depth)
                    sy = 1.0 - 0.025 * abs(pitch) * max(0.0, depth)
                    plane = np.array([[sx, 0.0, px * (1-sx) + dx], [0.0, sy, py * (1-sy) + dy], [0.0, 0.0, 1.0]])
                    layer_mats = {name: mat @ plane for name, mat in mats.items()}
                if isinstance(tile, MaskAwareSkinner):
                    warped = tile.warp_tight(
                        layer_mats,
                        out_scale=scale,
                        offset=pos,
                        flip_x=flip_x,
                        clip_bounds=canvas.size,
                    )
                    if warped is not None:
                        patch, dest = warped
                        canvas.alpha_composite(patch, dest)
                        if layer_alpha is not None and bone in layer_alpha:
                            layer_alpha[bone].alpha_composite(patch, dest)
                    continue
                m = flip_mat @ layer_mats[bone] if flip_x else layer_mats[bone]
                corners = np.array([[l, u], [r, u], [l, b], [r, b]]) @ m[:2, :2].T + m[:2, 2]
                lo = np.floor(corners.min(axis=0) * scale + pos - 1).astype(int)
                hi = np.ceil(corners.max(axis=0) * scale + pos + 1).astype(int)
                if hi[0] <= lo[0] or hi[1] <= lo[1]:
                    continue
                inv = np.linalg.inv(m)
                a = inv[:2, :2] / scale
                tr = a @ (lo - pos) + inv[:2, 2] - [l, u]
                patch = tile.transform(
                    tuple(hi - lo), Image.Transform.AFFINE,
                    tuple(np.column_stack([a, tr]).flatten()), Image.Resampling.BICUBIC,
                )
                canvas.alpha_composite(patch, tuple(lo))
                if layer_alpha is not None and bone in layer_alpha:
                    layer_alpha[bone].alpha_composite(patch, tuple(lo))
        else:
            if self.back_hair_tile is not None and self.back_hair_box is not None and "head" in mats:
                l, u, r, b = self.back_hair_box
                m = flip_mat @ mats["head"] if flip_x else mats["head"]
                corners = np.array([[l, u], [r, u], [l, b], [r, b]]) @ m[:2, :2].T + m[:2, 2]
                lo = np.floor(corners.min(axis=0) * scale + pos - 1).astype(int)
                hi = np.ceil(corners.max(axis=0) * scale + pos + 1).astype(int)
                if hi[0] > lo[0] and hi[1] > lo[1]:
                    inv = np.linalg.inv(m)
                    a = inv[:2, :2] / scale
                    tr = a @ (lo - pos) + inv[:2, 2] - [l, u]
                    hpatch = self.back_hair_tile.transform(
                        tuple(hi - lo), Image.Transform.AFFINE,
                        tuple(np.column_stack([a, tr]).flatten()), Image.Resampling.BICUBIC,
                    )
                    canvas.alpha_composite(hpatch, tuple(lo))
            patch = self.skinner.warp(self.flat, mats, out_scale=scale)
            if flip_x:
                patch = ImageOps.mirror(patch)
            dest = tuple(np.rint(pos - self.pad * scale).astype(int))
            canvas.alpha_composite(patch, dest)

        if show_pins:
            pen = ImageDraw.Draw(canvas)
            for k, (a, b) in pins.items():
                m = flip_mat @ mats[k] if flip_x else mats[k]
                p = mapped(m, a) * scale + pos
                q = mapped(m, b) * scale + pos
                pen.line([tuple(p), tuple(q)], fill="#63e9d2", width=2)
                pen.ellipse((p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3), fill="#fbe9ab", outline="#15383d")
