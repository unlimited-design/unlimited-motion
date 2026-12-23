"""Mask-aware geodesic 2D Dual-Complex (DQS) triangle skinning.

Eliminates cross-gap bleeding (e.g. a lifted arm pulling adjacent torso pixels)
by computing silhouette-interior geodesic distances, culling empty-air cells,
and rasterizing forward-skinned triangles with volume-preserving 2D Dual-Complex
Skinning directly at output scale in back-to-front bone order.
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def _segment_distance_grid(gx, gy, a, b):
    """Exact Euclidean distance from every (gx, gy) cell center to rest segment [a, b]."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return np.hypot(gx - a[0], gy - a[1])
    u = np.clip(((gx - a[0]) * vx + (gy - a[1]) * vy) / denom, 0.0, 1.0)
    return np.hypot(gx - (a[0] + u * vx), gy - (a[1] + u * vy))


def _fast_sweep_geodesic(seed_dist, cost, cycles=3):
    """Approximate weighted geodesic distance via vectorized 4-direction fast sweeping."""
    d = seed_dist.astype(np.float32, copy=True)
    c = cost.astype(np.float32, copy=False)
    diag_c = c * np.float32(1.41421356)
    h, w = d.shape

    for _ in range(cycles):
        for j in range(1, h):
            prev = d[j - 1]
            cand = prev + c[j]
            if w > 1:
                left = np.empty_like(prev)
                left[0] = np.inf
                left[1:] = prev[:-1] + diag_c[j, 1:]
                right = np.empty_like(prev)
                right[-1] = np.inf
                right[:-1] = prev[1:] + diag_c[j, :-1]
                cand = np.minimum(cand, np.minimum(left, right))
            d[j] = np.minimum(d[j], cand)

        for j in range(h - 2, -1, -1):
            prev = d[j + 1]
            cand = prev + c[j]
            if w > 1:
                left = np.empty_like(prev)
                left[0] = np.inf
                left[1:] = prev[:-1] + diag_c[j, 1:]
                right = np.empty_like(prev)
                right[-1] = np.inf
                right[:-1] = prev[1:] + diag_c[j, :-1]
                cand = np.minimum(cand, np.minimum(left, right))
            d[j] = np.minimum(d[j], cand)

        for i in range(1, w):
            prev = d[:, i - 1]
            cand = prev + c[:, i]
            if h > 1:
                up = np.empty_like(prev)
                up[0] = np.inf
                up[1:] = prev[:-1] + diag_c[1:, i]
                dn = np.empty_like(prev)
                dn[-1] = np.inf
                dn[:-1] = prev[1:] + diag_c[:-1, i]
                cand = np.minimum(cand, np.minimum(up, dn))
            d[:, i] = np.minimum(d[:, i], cand)

        for i in range(w - 2, -1, -1):
            prev = d[:, i + 1]
            cand = prev + c[:, i]
            if h > 1:
                up = np.empty_like(prev)
                up[0] = np.inf
                up[1:] = prev[:-1] + diag_c[1:, i]
                dn = np.empty_like(prev)
                dn[-1] = np.inf
                dn[:-1] = prev[1:] + diag_c[:-1, i]
                cand = np.minimum(cand, np.minimum(up, dn))
            d[:, i] = np.minimum(d[:, i], cand)

    return d


def _bilinear_sample(field, pts, scale_x, scale_y, air_penalty, pixel_scale):
    """Sample a (gh, gw) field at actor-space points with smooth outside penalty."""
    gh, gw = field.shape
    fx = pts[:, 0] * scale_x - 0.5
    fy = pts[:, 1] * scale_y - 0.5

    dx_out = np.maximum(0.0, np.maximum(-fx, fx - (gw - 1.0)))
    dy_out = np.maximum(0.0, np.maximum(-fy, fy - (gh - 1.0)))
    out_dist = np.hypot(dx_out, dy_out) * air_penalty * pixel_scale

    cx = np.clip(fx, 0.0, gw - 1.0001)
    cy = np.clip(fy, 0.0, gh - 1.0001)
    x0 = cx.astype(np.int32)
    y0 = cy.astype(np.int32)
    x1 = np.minimum(x0 + 1, gw - 1)
    y1 = np.minimum(y0 + 1, gh - 1)
    tx = cx - x0
    ty = cy - y0

    v00 = field[y0, x0]
    v10 = field[y0, x1]
    v01 = field[y1, x0]
    v11 = field[y1, x1]
    interp = (v00 * (1.0 - tx) * (1.0 - ty)
              + v10 * tx * (1.0 - ty)
              + v01 * (1.0 - tx) * ty
              + v11 * tx * ty)
    return interp + out_dist


def _prep_zone_mask(mask_arr, target_wh, blur_radius):
    """Return (sharp, blurred) float32 masks in [0, 1] matching cropped (w, h)."""
    w, h = target_wh
    arr = np.asarray(mask_arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    if arr.max(initial=0.0) > 1.5:
        arr = arr * np.float32(1.0 / 255.0)
    arr = np.clip(arr, 0.0, 1.0)
    if arr.shape != (h, w):
        u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        arr = np.asarray(Image.fromarray(u8, "L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) * np.float32(1.0 / 255.0)
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    blurred = (
        np.asarray(Image.fromarray(u8, "L").filter(ImageFilter.GaussianBlur(radius=float(blur_radius))), dtype=np.float32)
        * np.float32(1.0 / 255.0)
    )
    return arr, blurred


class MaskAwareSkinner:
    """Precomputes silhouette-aware geodesic bone weights and 2D DQS triangle mesh."""

    def __init__(
        self,
        image,
        rig,
        *,
        weights_dir=None,
        air_penalty=30.0,
        max_grid=144,
        subset_bones=None,
        mesh_step=None,
        pad_ratio=0.35,
        origin=(0, 0),
        actor_size=None,
        zone_masks=None,
    ):
        self.size = image.size
        w, h = self.size
        self.origin = (float(origin[0]), float(origin[1]))
        self.actor_size = tuple(actor_size) if actor_size is not None else self.size
        aw, ah = float(self.actor_size[0]), float(self.actor_size[1])
        ox_orig, oy_orig = self.origin

        if subset_bones is not None:
            selected = list(dict.fromkeys(b for b in subset_bones if b in rig["bones"]))
            self.bone_names = selected if selected else list(rig["bones"].keys())
        else:
            selected = []
            self.bone_names = list(rig["bones"].keys())

        self.air_penalty = float(air_penalty)
        pad_base = h if subset_bones is None else max(w, h)
        self.pad = math.ceil(pad_base * float(pad_ratio))

        # Downsampled silhouette cost grid for fast geodesic sweep.
        gscale = min(1.0, max_grid / max(w, h))
        gw = max(16, round(w * gscale))
        gh = max(16, round(h * gscale))
        self.scale_x = gw / w
        self.scale_y = gh / h
        self.pixel_scale = 0.5 * (w / gw + h / gh)

        alpha_full = np.asarray(image.getchannel("A"))
        alpha_g = np.asarray(image.getchannel("A").resize((gw, gh), Image.Resampling.BILINEAR))
        opaque = alpha_g >= 96
        has_gaps = bool(np.any(~opaque)) and bool(np.any(opaque))
        cost = (
            np.where(opaque, 1.0, self.air_penalty).astype(np.float32)
            if (has_gaps and self.air_penalty > 1.0)
            else np.ones((gh, gw), dtype=np.float32)
        )

        gy, gx = np.mgrid[0:gh, 0:gw]
        gx = gx.astype(np.float32) + 0.5
        gy = gy.astype(np.float32) + 0.5

        self.fields = {}
        custom_weights = {}
        weights_path = Path(weights_dir) if weights_dir else None

        for name in self.bone_names:
            b = rig["bones"][name]
            a = ((b["start"][0] * aw - ox_orig) * self.scale_x, (b["start"][1] * ah - oy_orig) * self.scale_y)
            end = ((b["end"][0] * aw - ox_orig) * self.scale_x, (b["end"][1] * ah - oy_orig) * self.scale_y)
            euclid = _segment_distance_grid(gx, gy, a, end)
            if has_gaps and self.air_penalty > 1.0:
                seed = np.full((gh, gw), np.inf, dtype=np.float32)
                near_seg = euclid <= 1.25
                if not np.any(near_seg):
                    iy, ix = np.unravel_index(int(np.argmin(euclid)), euclid.shape)
                    near_seg[iy, ix] = True
                seed[near_seg] = euclid[near_seg] * np.where(opaque[near_seg], 1.0, self.air_penalty * 0.5)
                geo = _fast_sweep_geodesic(seed, cost, cycles=3)
                self.fields[name] = (geo * self.pixel_scale).astype(np.float32)
            else:
                self.fields[name] = (euclid * self.pixel_scale).astype(np.float32)

            if weights_path is not None:
                wfile = weights_path / f"{name}.png"
                if wfile.is_file():
                    with Image.open(wfile) as wim:
                        wgray = wim.convert("L")
                        if self.actor_size != self.size or self.origin != (0.0, 0.0):
                            aw_i, ah_i = max(1, round(aw)), max(1, round(ah))
                            ox_i, oy_i = round(ox_orig), round(oy_orig)
                            wgray = wgray.resize((aw_i, ah_i), Image.Resampling.BILINEAR).crop(
                                (ox_i, oy_i, ox_i + w, oy_i + h)
                            )
                        arr = np.asarray(wgray.resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32)
                        custom_weights[name] = arr / 255.0

        # Build triangle mesh only over visible (non-empty) cells.
        if mesh_step is not None:
            step = max(2, int(mesh_step))
        elif subset_bones is not None:
            step = max(4, round(min(w, h) / 26))
        else:
            step = max(5, round(h / 36))
        xs = np.unique(np.append(np.arange(0, w, step), w))
        ys = np.unique(np.append(np.arange(0, h, step), h))
        ny, nx = len(ys), len(xs)

        zone_info = (
            self._prepare_torso_arm_zones(zone_masks, rig, (w, h), (aw, ah), (ox_orig, oy_orig), alpha_full)
            if (zone_masks and "body" in self.bone_names)
            else None
        )

        verts_local = []
        verts_sample = []
        verts_zone = []
        tris = []
        tri_zones = []
        vcache = {}
        watertight = subset_bones is not None

        if zone_info is not None:
            z_bools = zone_info["z_bools"]
            sh_seam = zone_info["sh_seam"]
            any_bool = alpha_full > 0

            solid_seam = np.zeros((ny - 1, nx - 1), dtype=bool)
            for j in range(ny - 1):
                y0, y1 = int(ys[j]), int(ys[j + 1])
                for i in range(nx - 1):
                    x0, x1 = int(xs[i]), int(xs[i + 1])
                    patch_a = alpha_full[y0:y1, x0:x1]
                    if patch_a.min() >= 32 and sh_seam[y0:y1, x0:x1].any():
                        solid_seam[j, i] = True

            seam_vert = np.zeros((ny, nx), dtype=bool)
            for j in range(ny - 1):
                for i in range(nx - 1):
                    if solid_seam[j, i]:
                        seam_vert[j:j + 2, i:i + 2] = True

            def add_zone_vert(rx, ry, sx, sy, z):
                key = (int(rx), int(ry), z)
                idx = vcache.get(key)
                if idx is None:
                    idx = len(verts_local)
                    vcache[key] = idx
                    verts_local.append((float(rx), float(ry)))
                    verts_sample.append((float(sx), float(sy)))
                    verts_zone.append(z)
                return idx

            def snap_in_mask(cx, cy, mask_bool):
                ix = min(w - 1, max(0, cx))
                iy = min(h - 1, max(0, cy))
                if mask_bool[iy, ix]:
                    return cx, cy
                x_lo, x_hi = max(0, cx - step), min(w, cx + step + 1)
                y_lo, y_hi = max(0, cy - step), min(h, cy + step + 1)
                ny_idx, nx_idx = np.nonzero(mask_bool[y_lo:y_hi, x_lo:x_hi])
                if len(nx_idx) == 0:
                    return cx, cy
                nx_idx = nx_idx + x_lo
                ny_idx = ny_idx + y_lo
                k = int(np.argmin((nx_idx - cx) ** 2 + (ny_idx - cy) ** 2))
                return int(nx_idx[k]), int(ny_idx[k])

            for j in range(ny - 1):
                y0, y1 = int(ys[j]), int(ys[j + 1])
                for i in range(nx - 1):
                    x0, x1 = int(xs[i]), int(xs[i + 1])
                    if alpha_full[y0:y1, x0:x1].max() == 0:
                        continue
                    corner_ij = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                    if solid_seam[j, i]:
                        ids = [add_zone_vert(cx, cy, *snap_in_mask(cx, cy, any_bool), 0) for (cx, cy) in corners]
                        tris.append((ids[0], ids[1], ids[2]))
                        tri_zones.append(0)
                        tris.append((ids[0], ids[2], ids[3]))
                        tri_zones.append(0)
                    else:
                        has_z = [z for z in (1, 2, 3) if z_bools[z][y0:y1, x0:x1].any()]
                        for z in has_z:
                            ids = []
                            for (ci, cj), (cx, cy) in zip(corner_ij, corners):
                                if seam_vert[cj, ci]:
                                    vz = 0
                                    sx, sy = snap_in_mask(cx, cy, any_bool)
                                else:
                                    vz = z
                                    sx, sy = snap_in_mask(cx, cy, z_bools[z])
                                ids.append(add_zone_vert(cx, cy, sx, sy, vz))
                            tris.append((ids[0], ids[1], ids[2]))
                            tri_zones.append(z)
                            tris.append((ids[0], ids[2], ids[3]))
                            tri_zones.append(z)
        else:
            def add_vert(rx, ry, sx, sy):
                key = (int(rx), int(ry)) if watertight else (int(rx), int(ry), int(sx), int(sy))
                idx = vcache.get(key)
                if idx is None:
                    idx = len(verts_local)
                    vcache[key] = idx
                    verts_local.append((float(rx), float(ry)))
                    verts_sample.append((float(sx), float(sy)))
                return idx

            def snap_neighborhood(cx, cy):
                ix = min(w - 1, max(0, cx))
                iy = min(h - 1, max(0, cy))
                if alpha_full[iy, ix] > 0:
                    return cx, cy
                x_lo, x_hi = max(0, cx - step), min(w, cx + step + 1)
                y_lo, y_hi = max(0, cy - step), min(h, cy + step + 1)
                ny_idx, nx_idx = np.nonzero(alpha_full[y_lo:y_hi, x_lo:x_hi] > 0)
                if len(nx_idx) == 0:
                    return cx, cy
                nx_idx = nx_idx + x_lo
                ny_idx = ny_idx + y_lo
                k = int(np.argmin((nx_idx - cx) ** 2 + (ny_idx - cy) ** 2))
                return int(nx_idx[k]), int(ny_idx[k])

            for j in range(ny - 1):
                y0, y1 = int(ys[j]), int(ys[j + 1])
                for i in range(nx - 1):
                    x0, x1 = int(xs[i]), int(xs[i + 1])
                    patch_a = alpha_full[y0:y1, x0:x1]
                    if patch_a.max() == 0:
                        continue
                    if watertight:
                        snap = snap_neighborhood if (has_gaps and self.air_penalty > 1.0) else (lambda cx, cy: (cx, cy))
                    elif has_gaps and self.air_penalty > 1.0:
                        oy, ox = np.nonzero(patch_a > 0)
                        oy = oy + y0
                        ox = ox + x0

                        def snap(cx, cy):
                            ix = min(w - 1, max(0, cx))
                            iy = min(h - 1, max(0, cy))
                            if alpha_full[iy, ix] > 0:
                                return cx, cy
                            k = int(np.argmin((ox - cx) ** 2 + (oy - cy) ** 2))
                            return int(ox[k]), int(oy[k])
                    else:
                        def snap(cx, cy):
                            return cx, cy

                    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                    ids = [add_vert(cx, cy, *snap(cx, cy)) for (cx, cy) in corners]
                    tris.append((ids[0], ids[1], ids[2]))
                    tris.append((ids[0], ids[2], ids[3]))

        self.src_pts = np.array(verts_local, dtype=np.float64) if verts_local else np.zeros((0, 2), dtype=np.float64)
        if len(self.src_pts) > 0 and (ox_orig != 0.0 or oy_orig != 0.0):
            self.rest_pts = self.src_pts + np.array([ox_orig, oy_orig], dtype=np.float64)
        else:
            self.rest_pts = self.src_pts
        sample_pts = np.array(verts_sample, dtype=np.float64) if verts_sample else np.zeros((0, 2), dtype=np.float64)
        self.tris = np.array(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
        self._tri_zone = np.array(tri_zones, dtype=np.int32) if (zone_info is not None and tri_zones) else None

        # Precompute normalized rest-pose skinning weights W[N, K].
        k_count = len(self.bone_names)
        if len(self.rest_pts) > 0:
            weights = np.empty((len(self.rest_pts), k_count), dtype=np.float64)
            r_rad = max(4.0, ah * 0.055) if subset_bones is not None else (h * 0.065)
            r2 = r_rad * r_rad
            for ki, name in enumerate(self.bone_names):
                d = _bilinear_sample(
                    self.fields[name], sample_pts, self.scale_x, self.scale_y, self.air_penalty, self.pixel_scale
                )
                wk = np.power(d * d + r2, -3.0)
                if name in custom_weights:
                    cw = _bilinear_sample(custom_weights[name], sample_pts, self.scale_x, self.scale_y, 0.0, 0.0)
                    wk = wk * (0.05 + 1.95 * np.clip(cw, 0.0, 1.0))
                weights[:, ki] = wk
            weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-20)
            if zone_info is not None:
                v_zone = np.array(verts_zone, dtype=np.int32)
                weights = self._apply_torso_arm_zone_masks(weights, sample_pts, v_zone, rig, zone_info, (aw, ah))
            elif rig.get("kind") == "human" and rig.get("facing", "front") == "front":
                weights = self._isolate_front_human_arms(weights, self.rest_pts, rig, (aw, ah))
            self.weights = weights
            self._dom_bone = np.argmax(weights, axis=1)

            # Painter's sort triangles by dominant bone index (rig parent/depth order).
            if len(self.tris) > 0:
                tri_w = weights[self.tris].mean(axis=1)
                dom_bone = np.argmax(tri_w, axis=1)
                order = np.argsort(dom_bone, kind="stable")
                self.tris = self.tris[order]
                if self._tri_zone is not None:
                    self._tri_zone = self._tri_zone[order]
        else:
            self.weights = np.zeros((0, k_count), dtype=np.float64)
            self._dom_bone = np.zeros(0, dtype=np.int64)

        self._t0 = self.tris[:, 0] if len(self.tris) else np.zeros(0, dtype=np.int32)
        self._t1 = self.tris[:, 1] if len(self.tris) else np.zeros(0, dtype=np.int32)
        self._t2 = self.tris[:, 2] if len(self.tris) else np.zeros(0, dtype=np.int32)
        if len(self.tris):
            self._s0x = self.src_pts[self._t0, 0].astype(np.float32)
            self._s1x = self.src_pts[self._t1, 0].astype(np.float32)
            self._s2x = self.src_pts[self._t2, 0].astype(np.float32)
            self._s0y = self.src_pts[self._t0, 1].astype(np.float32)
            self._s1y = self.src_pts[self._t1, 1].astype(np.float32)
            self._s2y = self.src_pts[self._t2, 1].astype(np.float32)
        else:
            empty_f = np.zeros(0, dtype=np.float32)
            self._s0x = self._s1x = self._s2x = empty_f
            self._s0y = self._s1y = self._s2y = empty_f

        # Precompute unique mesh edge pairs (e_u, e_v) and rest lengths for ARAP rigidity pass.
        if subset_bones is not None and len(self.tris) > 0 and len(self.rest_pts) > 0:
            n_v = len(self.rest_pts)
            raw_u = np.concatenate([self._t0, self._t1, self._t2])
            raw_v = np.concatenate([self._t1, self._t2, self._t0])
            eu = np.minimum(raw_u, raw_v)
            ev = np.maximum(raw_u, raw_v)
            valid_e = eu < ev
            eu = eu[valid_e]
            ev = ev[valid_e]
            packed = eu.astype(np.int64) * np.int64(n_v) + ev.astype(np.int64)
            uniq_packed = np.unique(packed)
            eu = (uniq_packed // np.int64(n_v)).astype(np.int32)
            ev = (uniq_packed % np.int64(n_v)).astype(np.int32)
            d_rest = self.rest_pts[ev] - self.rest_pts[eu]
            rest_len = np.hypot(d_rest[:, 0], d_rest[:, 1])
            keep_len = rest_len > 1e-6
            self.e_u = eu[keep_len]
            self.e_v = ev[keep_len]
            self.e_rest_len = rest_len[keep_len]

            deg = np.bincount(
                np.concatenate([self.e_u, self.e_v]), minlength=n_v
            ).astype(np.float64)
            max_w = self.weights.max(axis=1)
            joint_mask = np.where(max_w < 0.98, np.clip((0.98 - max_w) / 0.48, 0.0, 1.0), 0.0)
            self._arap_inv_deg = np.where(deg > 0.0, joint_mask / np.maximum(deg, 1.0), 0.0)[:, None]
            self._has_arap = bool(len(self.e_u) > 0 and np.any(joint_mask > 1e-4))
        else:
            self.e_u = np.zeros(0, dtype=np.int32)
            self.e_v = np.zeros(0, dtype=np.int32)
            self.e_rest_len = np.zeros(0, dtype=np.float64)
            self._arap_inv_deg = np.zeros((0, 1), dtype=np.float64)
            self._has_arap = False

        # Premultiply source RGBA in float32 for fringe-free bilinear edge sampling.
        src = np.asarray(image, dtype=np.float32)
        self._src_arr = src
        premul = src.copy()
        premul[:, :, :3] *= (src[:, :, 3:4] * np.float32(1.0 / 255.0))
        self._src_premul = premul
        self._last_flat_id = id(image)
        self._premul_cache = {id(image): premul}
        if zone_info is not None and self._tri_zone is not None:
            self._z_src_premul = {0: premul}
            for z, zm in zone_info["z_masks_full"].items():
                self._z_src_premul[z] = premul * zm[:, :, None]
        else:
            self._z_src_premul = None

    def _isolate_front_human_arms(self, weights, rest_pts, rig, actor_wh):
        """Prevent arm bone weights from bleeding into head/face/hair and torso/jacket hem
        in untagged front-facing weighted-mesh human rigs."""
        bones = rig.get("bones") or {}
        if "body" not in bones:
            return weights
        aw, ah = float(actor_wh[0]), float(actor_wh[1])
        name_to_idx = {n: i for i, n in enumerate(self.bone_names)}
        r_arm_idxs = [name_to_idx[b] for b in ("arm", "forearm", "hand") if b in name_to_idx]
        l_arm_idxs = [name_to_idx[b] for b in ("arm_far",) if b in name_to_idx]
        if not r_arm_idxs and not l_arm_idxs:
            return weights

        vx = rest_pts[:, 0]
        vy = rest_pts[:, 1]
        out = weights.copy()

        neck_y = float(bones["body"]["end"][1]) * ah
        pelvis_y = float(bones["body"]["start"][1]) * ah
        torso_cx = 0.5 * (float(bones["body"]["start"][0]) + float(bones["body"]["end"][0])) * aw
        blend_w = max(4.0, 0.032 * aw)
        blend_h = max(4.0, 0.030 * ah)

        # 1. Keep head/face/upper hair completely free of arm bone pull
        below_neck = np.clip((vy - (neck_y - 0.5 * blend_h)) / blend_h, 0.0, 1.0)
        for idx in r_arm_idxs + l_arm_idxs:
            out[:, idx] *= below_neck

        # 2. Keep torso / flared jacket hem free of right-arm pull
        if r_arm_idxs and "arm" in bones:
            sh_x = float(bones["arm"]["start"][0]) * aw
            sh_y = float(bones["arm"]["start"][1]) * ah
            el_x = float(bones["arm"]["end"][0]) * aw
            side_sign = 1.0 if sh_x >= torso_cx else -1.0
            # Outer torso wall stays at least as wide as shoulder + slight flare below armpit
            t_y = np.clip((vy - sh_y) / max(1.0, pelvis_y - sh_y), 0.0, 1.3)
            # Flare slightly outward toward the jacket hem so boxy/flared jackets stay locked to body
            bound_x = sh_x + side_sign * (0.025 * aw + 0.045 * aw * t_y)
            # Never cross past the elbow so the forearm/hand always stays 100% arm-driven
            if (el_x - sh_x) * side_sign > 0.03 * aw:
                max_wall = sh_x + 0.65 * (el_x - sh_x)
                bound_x = np.minimum(bound_x, max_wall) if side_sign > 0 else np.maximum(bound_x, max_wall)
            outside = (vx - bound_x) * side_sign
            arm_allow = np.clip((outside + 0.4 * blend_w) / (1.2 * blend_w), 0.0, 1.0)
            for idx in r_arm_idxs:
                out[:, idx] *= arm_allow

        # 3. Symmetrically keep torso / flared jacket hem free of left-arm (arm_far) pull
        if l_arm_idxs and "arm_far" in bones:
            sh_x = float(bones["arm_far"]["start"][0]) * aw
            sh_y = float(bones["arm_far"]["start"][1]) * ah
            el_x = float(bones["arm_far"]["end"][0]) * aw
            side_sign = 1.0 if sh_x >= torso_cx else -1.0
            t_y = np.clip((vy - sh_y) / max(1.0, pelvis_y - sh_y), 0.0, 1.3)
            bound_x = sh_x + side_sign * (0.025 * aw + 0.045 * aw * t_y)
            if (el_x - sh_x) * side_sign > 0.03 * aw:
                max_wall = sh_x + 0.45 * (el_x - sh_x)
                bound_x = np.minimum(bound_x, max_wall) if side_sign > 0 else np.maximum(bound_x, max_wall)
            outside = (vx - bound_x) * side_sign
            arm_allow = np.clip((outside + 0.4 * blend_w) / (1.2 * blend_w), 0.0, 1.0)
            for idx in l_arm_idxs:
                out[:, idx] *= arm_allow

        row_sum = out.sum(axis=1, keepdims=True)
        # If all weights collapsed to ~0 on a vertex, restore original weights
        valid = row_sum > 1e-12
        out = np.where(valid, out / np.maximum(row_sum, 1e-12), weights)
        return out

    def _prepare_torso_arm_zones(self, zone_masks, rig, layer_wh, actor_wh, origin_xy, alpha_full):
        """Build sharp/blurred torso & arm zone masks and solid shoulder-seam regions."""
        w, h = layer_wh
        aw, ah = actor_wh
        ox_orig, oy_orig = origin_xy
        m_torso = None
        m_left = None
        m_right = None
        for zk, raw_m in zone_masks.items():
            zset = {b.strip() for b in str(zk).split(",") if b.strip()}
            arr = np.asarray(raw_m, dtype=np.float32)
            if "body" in zset:
                m_torso = arr if m_torso is None else np.maximum(m_torso, arr)
            if "arm_far" in zset:
                m_left = arr if m_left is None else np.maximum(m_left, arr)
            if zset & {"arm", "forearm", "hand"}:
                m_right = arr if m_right is None else np.maximum(m_right, arr)

        has_left = m_left is not None and "arm_far" in self.bone_names
        has_right = m_right is not None and any(b in self.bone_names for b in ("arm", "forearm", "hand"))
        if m_torso is None or not (has_left or has_right):
            return None

        blur_r = max(4.0, 0.015 * ah)
        mt_s, mt_b = _prep_zone_mask(m_torso, (w, h), blur_r)
        if not np.any(mt_s > 0.05):
            return None
        if has_left:
            ml_s, ml_b = _prep_zone_mask(m_left, (w, h), blur_r)
            if not np.any(ml_s > 0.05):
                has_left = False
        if not has_left:
            ml_s = ml_b = np.zeros((h, w), dtype=np.float32)
        if has_right:
            mr_s, mr_b = _prep_zone_mask(m_right, (w, h), blur_r)
            if not np.any(mr_s > 0.05):
                has_right = False
        if not has_right:
            mr_s = mr_b = np.zeros((h, w), dtype=np.float32)
        if not (has_left or has_right):
            return None

        # When the garment's base silhouette (e.g. a unified jacket+sleeves path) was tagged "body"
        # while the individual sleeve shapes were tagged "arm_far"/"arm,forearm,hand", mt_s overlaps
        # most of ml_s / mr_s. In that case the explicit sleeve masks define the arms and must be
        # subtracted from mt_s so sleeves move freely while the torso remains locked to body!
        ov_l_frac = float(((mt_s > 0.25) & (ml_s > 0.25)).sum()) / max(1.0, float((ml_s > 0.25).sum())) if has_left else 0.0
        ov_r_frac = float(((mt_s > 0.25) & (mr_s > 0.25)).sum()) / max(1.0, float((mr_s > 0.25).sum())) if has_right else 0.0
        if ov_l_frac > 0.45 or ov_r_frac > 0.45:
            from scipy import ndimage as _ndi
            arm_union = np.maximum(ml_s if ov_l_frac > 0.45 else 0.0, mr_s if ov_r_frac > 0.45 else 0.0)
            # Dilate the sleeve mask by ~4px so the unified jacket's outer sleeve stroke moves with
            # the sleeve instead of leaving a 1-2px ghost outline behind on the body zone!
            pad_px = max(3, int(round(0.008 * ah)))
            arm_dil = _ndi.maximum_filter(arm_union, size=2 * pad_px + 1)
            mt_clean = np.clip(mt_s * (1.0 - arm_dil), 0.0, 1.0)
            if np.any(mt_clean > 0.05):
                mt_s, mt_b = _prep_zone_mask(mt_clean, (w, h), blur_r)

        gy_px, gx_px = np.mgrid[0:h, 0:w].astype(np.float32)
        ax_px = gx_px + np.float32(0.5 + ox_orig)
        ay_px = gy_px + np.float32(0.5 + oy_orig)
        rad = max(4.0, 0.050 * ah)
        in_lsh_img = np.zeros((h, w), dtype=np.float32)
        in_rsh_img = np.zeros((h, w), dtype=np.float32)
        if has_left:
            lsh = rig["bones"]["arm_far"]["start"]
            d_l = np.hypot(ax_px - np.float32(float(lsh[0]) * aw), ay_px - np.float32(float(lsh[1]) * ah))
            in_lsh_img = np.clip(1.0 - (d_l - np.float32(0.45 * rad)) / np.float32(0.65 * rad), 0.0, 1.0)
        if has_right and "arm" in rig["bones"]:
            rsh = rig["bones"]["arm"]["start"]
            d_r = np.hypot(ax_px - np.float32(float(rsh[0]) * aw), ay_px - np.float32(float(rsh[1]) * ah))
            in_rsh_img = np.clip(1.0 - (d_r - np.float32(0.45 * rad)) / np.float32(0.65 * rad), 0.0, 1.0)

        # Assign any untagged foreground detail pixels (e.g. dual-cuff strokes) to their nearest blurred zone.
        untagged = (alpha_full > 0) & (mt_s <= 0.05) & (ml_s <= 0.05) & (mr_s <= 0.05)
        u_body = untagged & (mt_b >= np.maximum(ml_b, mr_b))
        u_left = untagged & (~u_body) & (ml_b >= mr_b) if has_left else np.zeros((h, w), dtype=bool)
        u_right = untagged & (~u_body) & (~u_left) if has_right else np.zeros((h, w), dtype=bool)

        z_masks_full = {
            1: np.clip(mt_s + u_body.astype(np.float32), 0.0, 1.0),
            2: np.clip(ml_s * (1.0 - mt_s) + u_left.astype(np.float32), 0.0, 1.0),
            3: np.clip(mr_s * (1.0 - mt_s) + u_right.astype(np.float32), 0.0, 1.0),
        }
        z_bools = {z: (m > 0.05) & (alpha_full > 0) for z, m in z_masks_full.items()}
        ov_l = (mt_s > 0.25) & (ml_s > 0.25)
        ov_r = (mt_s > 0.25) & (mr_s > 0.25)
        sh_seam = (in_lsh_img > 0.0) | (in_rsh_img > 0.0) | ov_l | ov_r
        return {
            "has_left": has_left,
            "has_right": has_right,
            "mt_s": mt_s,
            "mt_b": mt_b,
            "ml_s": ml_s,
            "ml_b": ml_b,
            "mr_s": mr_s,
            "mr_b": mr_b,
            "z_masks_full": z_masks_full,
            "z_bools": z_bools,
            "sh_seam": sh_seam,
            "rad": rad,
        }

    def _apply_torso_arm_zone_masks(self, weights, sample_pts, v_zone, rig, zone_info, actor_wh):
        """Lock torso vertices to ``body`` outside shoulder discs and cross-fade smoothly inside them."""
        aw, ah = actor_wh
        has_left = zone_info["has_left"]
        has_right = zone_info["has_right"]
        rad = zone_info["rad"]

        mt = _bilinear_sample(zone_info["mt_s"], sample_pts, 1.0, 1.0, 0.0, 0.0)
        ml = _bilinear_sample(zone_info["ml_s"], sample_pts, 1.0, 1.0, 0.0, 0.0)
        mr = _bilinear_sample(zone_info["mr_s"], sample_pts, 1.0, 1.0, 0.0, 0.0)
        mt_b = _bilinear_sample(zone_info["mt_b"], sample_pts, 1.0, 1.0, 0.0, 0.0)
        ml_b = _bilinear_sample(zone_info["ml_b"], sample_pts, 1.0, 1.0, 0.0, 0.0)
        mr_b = _bilinear_sample(zone_info["mr_b"], sample_pts, 1.0, 1.0, 0.0, 0.0)

        n_verts = len(self.rest_pts)
        in_lsh = np.zeros(n_verts, dtype=np.float64)
        in_rsh = np.zeros(n_verts, dtype=np.float64)
        if has_left:
            lsh = rig["bones"]["arm_far"]["start"]
            d_l = np.hypot(self.rest_pts[:, 0] - float(lsh[0]) * aw, self.rest_pts[:, 1] - float(lsh[1]) * ah)
            in_lsh = np.clip(1.0 - (d_l - 0.45 * rad) / (0.65 * rad), 0.0, 1.0)
        if has_right and "arm" in rig["bones"]:
            rsh = rig["bones"]["arm"]["start"]
            d_r = np.hypot(self.rest_pts[:, 0] - float(rsh[0]) * aw, self.rest_pts[:, 1] - float(rsh[1]) * ah)
            in_rsh = np.clip(1.0 - (d_r - 0.45 * rad) / (0.65 * rad), 0.0, 1.0)
        in_sh = np.maximum(in_lsh, in_rsh)

        no_sharp = (mt <= 0.35) & (ml <= 0.35) & (mr <= 0.35)
        is_torso = (mt > 0.35) | (no_sharp & (mt_b > np.maximum(ml_b, mr_b)))
        if has_left and has_right:
            is_left = (ml > mr) | ((ml == mr) & (ml_b >= mr_b))
        elif has_left:
            is_left = np.ones(n_verts, dtype=bool)
        else:
            is_left = np.zeros(n_verts, dtype=bool)

        mb0 = (1.0 - in_sh) * np.where(is_torso, 1.0, 0.0) + in_sh * mt_b
        ml0 = (1.0 - in_sh) * np.where((~is_torso) & is_left, 1.0, 0.0) + in_lsh * ml_b
        mr0 = (1.0 - in_sh) * np.where((~is_torso) & (~is_left), 1.0, 0.0) + in_rsh * mr_b

        mult_body = np.where(v_zone == 1, 1.0, np.where(v_zone == 0, mb0, 0.0))
        mult_left = np.where(v_zone == 2, 1.0, np.where(v_zone == 0, ml0, 0.0))
        mult_right = np.where(v_zone == 3, 1.0, np.where(v_zone == 0, mr0, 0.0))

        raw_weights = weights.copy()
        for ki, name in enumerate(self.bone_names):
            if name == "body":
                weights[:, ki] *= mult_body
            elif name == "arm_far" and has_left:
                weights[:, ki] *= mult_left
            elif name in ("arm", "forearm", "hand") and has_right:
                weights[:, ki] *= mult_right

        w_sum = weights.sum(axis=1, keepdims=True)
        valid = w_sum[:, 0] >= 1e-6
        return np.where(valid[:, None], weights / np.maximum(w_sum, 1e-20), raw_weights)

    def _pose_lbs(self, mats):
        posed = np.zeros_like(self.rest_pts)
        for ki, name in enumerate(self.bone_names):
            m = mats[name]
            posed += self.weights[:, ki:ki + 1] * (self.rest_pts @ m[:2, :2].T + m[:2, 2])
        return posed

    def _pose_vertices(self, mats):
        """Volume-preserving 2D Dual-Complex Skinning (2D DQS) in actor pixel space."""
        if len(self.rest_pts) == 0:
            return np.zeros((0, 2), dtype=np.float64)

        k_count = len(self.bone_names)
        qr_re = np.empty(k_count, dtype=np.float64)
        qr_im = np.empty(k_count, dtype=np.float64)
        qd_re = np.empty(k_count, dtype=np.float64)
        qd_im = np.empty(k_count, dtype=np.float64)
        rigid = np.ones(k_count, dtype=bool)

        for ki, name in enumerate(self.bone_names):
            m = mats[name]
            a, b, tx = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
            c, d, ty = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
            det = a * d - b * c
            if det <= 1e-6:
                return self._pose_lbs(mats)
            if (
                abs(a * a + c * c - 1.0) > 1e-4
                or abs(b * b + d * d - 1.0) > 1e-4
                or abs(a * b + c * d) > 1e-4
            ):
                rigid[ki] = False
            # Nearest pure rotation angle via closed-form 2D polar decomposition.
            half = 0.5 * math.atan2(c - b, a + d)
            cr = math.cos(half)
            sr = math.sin(half)
            qr_re[ki] = cr
            qr_im[ki] = sr
            # 2D Dual-Complex dual part: q_d = 0.5 * t * conj(q_r) so t = 2 * q_d * q_r.
            qd_re[ki] = 0.5 * (tx * cr + ty * sr)
            qd_im[ki] = 0.5 * (ty * cr - tx * sr)

        # Shortest-path sign alignment per vertex against its dominant bone.
        ref_re = qr_re[self._dom_bone][:, None]
        ref_im = qr_im[self._dom_bone][:, None]
        dots = ref_re * qr_re[None, :] + ref_im * qr_im[None, :]
        sw = np.where(dots < 0.0, -self.weights, self.weights)

        sum_r_re = sw @ qr_re
        sum_r_im = sw @ qr_im
        sum_d_re = sw @ qd_re
        sum_d_im = sw @ qd_im

        norm2 = sum_r_re * sum_r_re + sum_r_im * sum_r_im
        degenerate = norm2 <= 1e-12
        inv_norm2 = 1.0 / np.where(degenerate, 1.0, norm2)

        # Exact blended rotation R(theta) = q_r^2 and translation t = 2 * q_d * q_r.
        cos_t = (sum_r_re * sum_r_re - sum_r_im * sum_r_im) * inv_norm2
        sin_t = (2.0 * sum_r_re * sum_r_im) * inv_norm2
        t_x = 2.0 * (sum_d_re * sum_r_re - sum_d_im * sum_r_im) * inv_norm2
        t_y = 2.0 * (sum_d_re * sum_r_im + sum_d_im * sum_r_re) * inv_norm2

        px = self.rest_pts[:, 0]
        py = self.rest_pts[:, 1]
        posed = np.empty_like(self.rest_pts)
        posed[:, 0] = cos_t * px - sin_t * py + t_x
        posed[:, 1] = sin_t * px + cos_t * py + t_y

        if np.any(degenerate) or not np.all(rigid):
            lbs = self._pose_lbs(mats)
            if not np.all(rigid):
                non_rigid_w = np.clip(self.weights[:, ~rigid].sum(axis=1), 0.0, 1.0)[:, None]
                posed = posed * (1.0 - non_rigid_w) + lbs * non_rigid_w
            if np.any(degenerate):
                posed[degenerate] = lbs[degenerate]
        return posed

    def _rasterize_subset(self, idx_keep, src_premul, x2, y2, a0, b0, a1, b1, denom, minx, maxx, miny, maxy, out_w, out_h):
        k_minx = minx[idx_keep]
        k_miny = miny[idx_keep]
        k_bw = maxx[idx_keep] - k_minx + 1
        k_bh = maxy[idx_keep] - k_miny + 1
        k_area = (k_bw * k_bh).astype(np.int64)

        k_inv_d = (1.0 / denom[idx_keep]).astype(np.float32)
        k_a0 = a0[idx_keep] * k_inv_d
        k_b0 = b0[idx_keep] * k_inv_d
        k_a1 = a1[idx_keep] * k_inv_d
        k_b1 = b1[idx_keep] * k_inv_d
        k_x2 = x2[idx_keep]
        k_y2 = y2[idx_keep]
        k_s0x, k_s1x, k_s2x = self._s0x[idx_keep], self._s1x[idx_keep], self._s2x[idx_keep]
        k_s0y, k_s1y, k_s2y = self._s0y[idx_keep], self._s1y[idx_keep], self._s2y[idx_keep]

        dst_x = np.full((out_h, out_w), -1.0, dtype=np.float32)
        dst_y = np.full((out_h, out_w), -1.0, dtype=np.float32)

        n_keep = len(idx_keep)
        max_batch_pixels = 300_000
        start = 0
        while start < n_keep:
            cum = np.cumsum(k_area[start:])
            fit = int(np.searchsorted(cum, max_batch_pixels, side="right"))
            end = start + max(1, fit)
            b_area = k_area[start:end]
            total = int(b_area.sum())
            b_n = end - start
            local_tri = np.repeat(np.arange(b_n, dtype=np.int32), b_area)
            offsets = np.empty(b_n, dtype=np.int64)
            offsets[0] = 0
            if b_n > 1:
                np.cumsum(b_area[:-1], out=offsets[1:])
            pix = np.arange(total, dtype=np.int64) - offsets[local_tri]
            bw_rep = k_bw[start:end][local_tri]
            px = (k_minx[start:end][local_tri] + (pix % bw_rep)).astype(np.int32)
            py = (k_miny[start:end][local_tri] + (pix // bw_rep)).astype(np.int32)

            tri_g = local_tri + start
            dx = (px.astype(np.float32) + np.float32(0.5)) - k_x2[tri_g]
            dy = (py.astype(np.float32) + np.float32(0.5)) - k_y2[tri_g]
            l0 = k_a0[tri_g] * dx + k_b0[tri_g] * dy
            l1 = k_a1[tri_g] * dx + k_b1[tri_g] * dy
            l2 = np.float32(1.0) - l0 - l1
            inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
            if np.any(inside):
                t_in = tri_g[inside]
                px_in = px[inside]
                py_in = py[inside]
                l0_in = l0[inside]
                l1_in = l1[inside]
                l2_in = l2[inside]
                dst_x[py_in, px_in] = l0_in * k_s0x[t_in] + l1_in * k_s1x[t_in] + l2_in * k_s2x[t_in]
                dst_y[py_in, px_in] = l0_in * k_s0y[t_in] + l1_in * k_s1y[t_in] + l2_in * k_s2y[t_in]
            start = end

        w, h = self.size
        valid = (dst_x >= 0.0) & (dst_x <= float(w)) & (dst_y >= 0.0) & (dst_y <= float(h))
        out = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        if np.any(valid):
            vx = np.clip(dst_x[valid] - np.float32(0.5), 0.0, max(0.0, w - 1.0001))
            vy = np.clip(dst_y[valid] - np.float32(0.5), 0.0, max(0.0, h - 1.0001))
            ix = vx.astype(np.int32)
            iy = vy.astype(np.int32)
            ix1 = np.minimum(ix + 1, w - 1)
            iy1 = np.minimum(iy + 1, h - 1)
            fx = (vx - ix)[:, None]
            fy = (vy - iy)[:, None]
            c = (
                src_premul[iy, ix] * (1.0 - fx) * (1.0 - fy)
                + src_premul[iy, ix1] * fx * (1.0 - fy)
                + src_premul[iy1, ix] * (1.0 - fx) * fy
                + src_premul[iy1, ix1] * fx * fy
            )
            alpha = c[:, 3:4]
            nz = alpha[:, 0] > 0.5
            if np.any(nz):
                c[nz, :3] *= np.float32(255.0) / alpha[nz]
            c[~nz] = 0.0
            out[valid] = np.clip(np.rint(c), 0, 255).astype(np.uint8)
        return Image.fromarray(out, "RGBA")

    def _rasterize(self, posed_out, out_w, out_h):
        """Vectorized back-to-front triangle rasterization with premultiplied bilinear sampling."""
        if len(self.tris) == 0 or out_w <= 0 or out_h <= 0:
            return Image.new("RGBA", (max(1, out_w), max(1, out_h)), (0, 0, 0, 0))

        pts = posed_out.astype(np.float32, copy=False)
        x0, y0 = pts[self._t0, 0], pts[self._t0, 1]
        x1, y1 = pts[self._t1, 0], pts[self._t1, 1]
        x2, y2 = pts[self._t2, 0], pts[self._t2, 1]

        a0 = y1 - y2
        b0 = x2 - x1
        a1 = y2 - y0
        b1 = x0 - x2
        denom = a0 * (x0 - x2) + b0 * (y0 - y2)

        minx = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
        maxx = np.minimum(out_w - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
        miny = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
        maxy = np.minimum(out_h - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

        keep = (np.abs(denom) >= 1e-6) & (maxx >= minx) & (maxy >= miny)
        if not np.any(keep):
            return Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))

        if self._tri_zone is None or self._z_src_premul is None:
            return self._rasterize_subset(
                np.nonzero(keep)[0], self._src_premul, x2, y2, a0, b0, a1, b1, denom, minx, maxx, miny, maxy, out_w, out_h
            )

        canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
        for pass_z in (1, 0, 2, 3):
            pkeep = keep & (self._tri_zone == pass_z)
            if not np.any(pkeep):
                continue
            part = self._rasterize_subset(
                np.nonzero(pkeep)[0], self._z_src_premul[pass_z], x2, y2, a0, b0, a1, b1, denom, minx, maxx, miny, maxy, out_w, out_h
            )
            canvas.alpha_composite(part)
        return canvas

    def warp(self, flat, mats, out_scale=1.0):
        """Forward-skin visible triangles and rasterize directly at target output scale."""
        if flat is not None and id(flat) != self._last_flat_id and flat.size == self.size:
            fid = id(flat)
            premul = self._premul_cache.get(fid)
            if premul is None:
                src = np.asarray(flat, dtype=np.float32)
                premul = src.copy()
                premul[:, :, :3] *= (src[:, :, 3:4] * np.float32(1.0 / 255.0))
                if len(self._premul_cache) > 24:
                    self._premul_cache.clear()
                self._premul_cache[fid] = premul
            self._src_premul = premul
            self._last_flat_id = fid
        w, h = self.size
        out_w = max(1, round((w + 2 * self.pad) * out_scale))
        out_h = max(1, round((h + 2 * self.pad) * out_scale))
        if len(self.tris) == 0:
            return Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))

        posed = self._pose_vertices(mats)
        ox, oy = self.origin
        posed_out = (posed + np.array([self.pad - ox, self.pad - oy], dtype=np.float64)) * float(out_scale)
        return self._rasterize(posed_out, out_w, out_h)

    def _regularize_edge_lengths(self, posed, iters=2, blend=0.25):
        """Fast vectorized Jacobi edge-length rigidity pass on interior joint vertices."""
        if not self._has_arap or iters <= 0 or blend <= 0.0:
            return posed
        out = posed.copy()
        eu = self.e_u
        ev = self.e_v
        rest_len = self.e_rest_len
        n_v = len(out)
        step_w = float(blend) * self._arap_inv_deg
        for _ in range(int(iters)):
            dx = out[ev, 0] - out[eu, 0]
            dy = out[ev, 1] - out[eu, 1]
            cur_len = np.hypot(dx, dy)
            scale = 0.5 * (1.0 - rest_len / np.maximum(cur_len, 1e-8))
            cx = scale * dx
            cy = scale * dy
            sum_x = np.bincount(eu, weights=cx, minlength=n_v) - np.bincount(ev, weights=cx, minlength=n_v)
            sum_y = np.bincount(eu, weights=cy, minlength=n_v) - np.bincount(ev, weights=cy, minlength=n_v)
            out[:, 0] += step_w[:, 0] * sum_x
            out[:, 1] += step_w[:, 0] * sum_y
        return out

    def warp_tight(self, mats, out_scale=1.0, *, offset=(0.0, 0.0), flip_x=False, clip_bounds=None, arap_iters=2):
        """Forward-skin and rasterize only the tight bounding box of visible triangles.

        Returns (patch_rgba, (lo_x, lo_y)) in scaled actor coordinates (shifted by offset),
        or None if empty or clipped outside bounds.
        """
        if len(self.tris) == 0:
            return None

        posed = self._pose_vertices(mats)
        if arap_iters > 0 and self._has_arap:
            posed = self._regularize_edge_lengths(posed, iters=arap_iters, blend=0.25)
        if flip_x:
            posed = posed.copy()
            posed[:, 0] = float(self.actor_size[0]) - posed[:, 0]
        posed_screen = posed * float(out_scale)
        posed_screen[:, 0] += float(offset[0])
        posed_screen[:, 1] += float(offset[1])

        lo_x = int(math.floor(float(posed_screen[:, 0].min()) - 1.0))
        lo_y = int(math.floor(float(posed_screen[:, 1].min()) - 1.0))
        hi_x = int(math.ceil(float(posed_screen[:, 0].max()) + 1.0))
        hi_y = int(math.ceil(float(posed_screen[:, 1].max()) + 1.0))
        if clip_bounds is not None:
            lo_x = max(0, lo_x)
            lo_y = max(0, lo_y)
            hi_x = min(int(clip_bounds[0]), hi_x)
            hi_y = min(int(clip_bounds[1]), hi_y)
        out_w = hi_x - lo_x
        out_h = hi_y - lo_y
        if out_w <= 0 or out_h <= 0:
            return None

        posed_screen[:, 0] -= lo_x
        posed_screen[:, 1] -= lo_y
        patch = self._rasterize(posed_screen, out_w, out_h)
        return patch, (lo_x, lo_y)
