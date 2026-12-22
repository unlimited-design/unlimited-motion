"""Transparency and border cleanup for uploaded reference images."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage


def _clean_debris_mask(fg, min_frac=0.004):
    """Remove tiny disconnected background specks while preserving real limbs/props."""
    labeled, num = ndimage.label(fg)
    if num <= 1:
        return fg
    sizes = ndimage.sum(fg, labeled, range(1, num + 1))
    largest = float(np.max(sizes)) if len(sizes) else 0.0
    if largest <= 0:
        return fg
    keep_thresh = max(12.0, largest * min_frac)
    keep = np.zeros(num + 1, dtype=bool)
    for idx, sz in enumerate(sizes, start=1):
        if sz >= keep_thresh:
            keep[idx] = True
    cleaned = keep[labeled]
    return cleaned if cleaned.any() else fg


def _decontaminate_fringe(rgba_arr, fg_mask, bg_fill):
    """Remove 1-2px background-colored halos along newly cut silhouette edges."""
    out = rgba_arr.copy()
    eroded = ndimage.binary_erosion(fg_mask, iterations=1)
    if not eroded.any():
        return out
    edge = fg_mask & ~eroded
    if not edge.any():
        return out

    # Replace RGB of edge pixels close to bg_fill with nearest interior pixel RGB (eliminates white/teal halo)
    _, indices = ndimage.distance_transform_edt(~eroded, return_indices=True)
    nearest_y = indices[0][edge]
    nearest_x = indices[1][edge]
    bg_vec = np.array(bg_fill, dtype=np.float32)
    edge_rgb = out[edge, :3].astype(np.float32)
    dist_bg = np.linalg.norm(edge_rgb - bg_vec, axis=1)
    # Pixels whose color is heavily contaminated by background color get interior color + softened alpha
    halo_mask = dist_bg < 95.0
    if halo_mask.any():
        ey, ex = np.nonzero(edge)
        hy, hx = ey[halo_mask], ex[halo_mask]
        out[hy, hx, :3] = out[nearest_y[halo_mask], nearest_x[halo_mask], :3]
        # Feather edge alpha gently (185..235) to keep anti-aliased silhouettes crisp without jagged steps
        soft = np.clip(170.0 + (dist_bg[halo_mask] / 95.0) * 85.0, 170, 245).astype(np.uint8)
        out[hy, hx, 3] = np.minimum(out[hy, hx, 3], soft)
    return out


def has_meaningful_transparency(rgba_or_alpha):
    """Distinguish genuinely transparent cutouts from opaque screenshots with tiny rounded corners.

    Returns True only when a non-trivial share of the canvas (>=5%) AND outer border (>=22%)
    is actually transparent (alpha < 24).
    """
    alpha = np.asarray(rgba_or_alpha.getchannel("A") if rgba_or_alpha.mode != "L" else rgba_or_alpha)
    if alpha.size == 0:
        return False
    trans_ratio = float((alpha < 24).mean())
    b = max(1, min(4, alpha.shape[0] // 40, alpha.shape[1] // 40))
    border = np.concatenate([
        alpha[:b, :].ravel(), alpha[-b:, :].ravel(),
        alpha[:, :b].ravel(), alpha[:, -b:].ravel(),
    ])
    border_trans = float((border < 24).mean()) if border.size else 0.0
    return trans_ratio >= 0.05 and border_trans >= 0.22


def _dominant_border_background(rgb_arr, alpha_arr):
    """Estimate dominant solid background RGB from an inset perimeter ring (robust to rounded corners
    and portraits whose torso/legs touch the bottom edge).
    """
    h, w, _ = rgb_arr.shape
    inset = min(4, max(1, min(h, w) // 50))
    ring_rgb = np.concatenate([
        rgb_arr[inset, inset:w - inset],
        rgb_arr[h - 1 - inset, inset:w - inset],
        rgb_arr[inset:h - inset, inset],
        rgb_arr[inset:h - inset, w - 1 - inset],
    ], axis=0)
    ring_a = np.concatenate([
        alpha_arr[inset, inset:w - inset],
        alpha_arr[h - 1 - inset, inset:w - inset],
        alpha_arr[inset:h - inset, inset],
        alpha_arr[inset:h - inset, w - 1 - inset],
    ], axis=0)
    valid = ring_a > 200
    pts = ring_rgb[valid] if valid.any() else ring_rgb
    # Quantize to 12-level bins to find the dominant perimeter cluster
    bins = (pts // 12) * 12
    vals, cnts = np.unique(bins, axis=0, return_counts=True)
    best_i = int(np.argmax(cnts))
    best_bin = vals[best_i]
    coverage = float(cnts[best_i] / max(1, len(pts)))
    in_cluster = np.all(bins == best_bin, axis=1)
    bg_rgb = tuple(int(np.median(pts[in_cluster, c])) for c in range(3))
    cluster_std = float(pts[in_cluster].astype(np.float32).std()) if in_cluster.sum() > 1 else 0.0
    return bg_rgb, coverage, cluster_std


def _border_connected_bg_mask(rgb_arr, alpha_arr, bg_fill, thresh):
    """Find all pixels connected to the image perimeter whose color matches bg_fill within thresh,
    plus any existing tiny transparent border pixels (such as rounded screenshot corners).
    Interior matching colors (e.g., white eyes or shirt highlights) are NEVER removed.
    """
    h, w, _ = rgb_arr.shape
    bg_vec = np.array(bg_fill, dtype=np.float32)
    dist = np.linalg.norm(rgb_arr.astype(np.float32) - bg_vec, axis=-1)
    # Use slightly tighter Euclidean threshold (scaled ~1.25x of per-channel thresh)
    euclid_thresh = float(thresh) * 1.25
    bg_cand = (dist <= euclid_thresh) | (alpha_arr < 180)
    # Pad by 1px of True around perimeter so every border-touching background pixel merges cleanly
    padded = np.pad(bg_cand, 1, mode="constant", constant_values=True)
    labeled, _ = ndimage.label(padded)
    # Component label at (0, 0) is the unified exterior background touching the outer border!
    ext_label = labeled[0, 0]
    bg_mask = (labeled[1:-1, 1:-1] == ext_label)
    return bg_mask


def isolate_uploaded_image(image_or_path, thresh=32, *, clean_debris=True, dehalo=True):
    """Isolate subject foreground from transparent or solid/near-solid background.

    Handles:
    - Truly transparent PNG cutouts (preserves native alpha, cleans stray specks)
    - Opaque images AND macOS rounded-corner screenshots (<5% corner alpha) on solid/near-solid backgrounds
    - Portraits whose bottom torso/jeans touch the bottom border (uses inset-ring dominant background clustering)
    - Edge fringe color decontamination (anti-halo) and subtle anti-aliased alpha smoothing.
    """
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as raw:
            rgba = ImageOps.exif_transpose(raw).convert("RGBA")
    else:
        rgba = image_or_path.convert("RGBA")

    rgba_arr = np.asarray(rgba, dtype=np.uint8).copy()
    alpha_arr = rgba_arr[:, :, 3]
    was_floodfilled = False
    bg_fill = (255, 255, 255)

    if not has_meaningful_transparency(rgba):
        rgb_arr = rgba_arr[:, :, :3]
        bg_fill, bg_cov, bg_std = _dominant_border_background(rgb_arr, alpha_arr)
        # If border is predominantly uniform solid color, adapt threshold cleanly
        eff_thresh = float(thresh)
        if bg_std < 3.0 and bg_cov >= 0.35:
            # Pure digital solid background (e.g. #FFFFFF): tighter threshold protects white collars & light clothing!
            eff_thresh = min(eff_thresh, 16.0)
        bg_mask = _border_connected_bg_mask(rgb_arr, alpha_arr, bg_fill, eff_thresh)
        fg = ~bg_mask
        # If tight threshold barely removed anything (< 3%), retry with requested/wider tolerance once
        if fg.mean() > 0.97 and eff_thresh < max(float(thresh), 40.0):
            bg_mask = _border_connected_bg_mask(rgb_arr, alpha_arr, bg_fill, max(float(thresh), 40.0))
            fg = ~bg_mask
        if not fg.any() or fg.mean() > 0.985:
            raise ValueError("未能自动抠出主体：请上传透明底 PNG，或背景颜色更统一的纯色底角色图")
        # For pure digital solid backgrounds (low variance), also open ONLY ultra-flat enclosed digital
        # gaps between bent arms/waist or legs (strictly below y >= 0.42, near-zero variance so white
        # shirt collars or highlights with shading texture are NEVER punched out!).
        if bg_std < 2.5 and bg_cov >= 0.35:
            h_img, w_img = fg.shape
            bg_vec = np.array(bg_fill, dtype=np.float32)
            dist_all = np.linalg.norm(rgb_arr.astype(np.float32) - bg_vec, axis=-1)
            pure_bg = fg & (dist_all <= 6.0)
            if pure_bg.any():
                hole_lbl, hole_n = ndimage.label(pure_bg)
                min_hole = max(140, int(0.004 * h_img * w_img))
                max_hole = int(0.10 * h_img * w_img)
                for hi in range(1, hole_n + 1):
                    hmask = (hole_lbl == hi)
                    area = int(hmask.sum())
                    if min_hole <= area <= max_hole:
                        ys = np.nonzero(hmask)[0]
                        if int(ys.min()) >= int(0.45 * h_img):
                            h_std = float(rgb_arr[hmask].astype(np.float32).std())
                            h_mean_d = float(dist_all[hmask].mean())
                            if h_std <= 1.2 and h_mean_d <= 3.5:
                                fg[hmask] = False
        if clean_debris:
            fg = _clean_debris_mask(fg)
        rgba_arr[:, :, 3] = (fg * 255).astype(np.uint8)
        if dehalo:
            rgba_arr = _decontaminate_fringe(rgba_arr, fg, bg_fill)
        rgba = Image.fromarray(rgba_arr, "RGBA")
        was_floodfilled = True
    elif clean_debris:
        fg = alpha_arr > 20
        cleaned = _clean_debris_mask(fg)
        if cleaned.any() and cleaned.sum() < fg.sum():
            rgba_arr[~cleaned, 3] = 0
            rgba = Image.fromarray(rgba_arr, "RGBA")

    bbox = rgba.getchannel("A").getbbox()
    if not bbox:
        raise ValueError("上传图片中没有可见前景内容")
    cropped = rgba.crop(bbox)
    if was_floodfilled and dehalo:
        # Subtle 0.35px alpha smoothing prevents stair-step jaggies along curved outlines
        a = cropped.getchannel("A")
        a_soft = a.filter(ImageFilter.GaussianBlur(radius=0.35))
        a_np = np.asarray(a, dtype=np.uint8)
        s_np = np.asarray(a_soft, dtype=np.uint8)
        interior = ndimage.binary_erosion(a_np > 200, iterations=1)
        merged = np.where(interior, a_np, np.minimum(a_np, s_np))
        cropped.putalpha(Image.fromarray(merged, "L"))
    return cropped
