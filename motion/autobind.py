"""Fit rest-pose guides to a visible silhouette. This is a geometric initialization."""
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageChops
from scipy import ndimage

from .actor import STATIC, bound_image
from unlimited_motion.io import local, raster


def runs(indices):
    if not len(indices):
        return []
    cuts = np.flatnonzero(np.diff(indices) > 1) + 1
    return [a for a in np.split(indices, cuts) if len(a)]


def _row_spans(pixels):
    """For each row y, return (left_x, right_x, width, center_x) of opaque pixels or None."""
    h, w = pixels.shape
    spans = []
    for y in range(h):
        xs = np.flatnonzero(pixels[y])
        if len(xs) >= 2:
            l, r = int(xs[0]), int(xs[-1])
            spans.append((l, r, r - l + 1, 0.5 * (l + r)))
        else:
            spans.append(None)
    return spans


def _fit_upper_body_anatomy(pixels, bounds, size, rig):
    """Contour-based anatomy fitting for human upper-body portraits.

    Scans actual opaque row widths to locate the head crown, neck pinch,
    shoulder span, and torso center so no arm or neck pivot floats in air.
    """
    l, top, r, bottom = bounds
    w, h = size
    box_h = max(1, bottom - top)
    box_w = max(1, r - l)
    spans = _row_spans(pixels)

    def span_at(frac_y):
        y = int(np.clip(round(top + frac_y * box_h), top, bottom - 1))
        for dy in (0, -1, 1, -2, 2, -4, 4):
            yy = int(np.clip(y + dy, top, bottom - 1))
            if spans[yy] is not None:
                return yy, spans[yy]
        return y, (l, r, box_w, 0.5 * (l + r))

    # 1. Find neck pinch: only accept a TRUE interior pinch narrower than head above it.
    #    On long-haired portraits where flowing hair fills the neck valley, fall back cleanly
    #    to the anatomical neck / shoulder-inflection line (~0.33-0.36 of portrait height).
    head_lo = int(np.clip(round(top + 0.08 * box_h), top, bottom - 1))
    head_hi = int(np.clip(round(top + 0.28 * box_h), head_lo + 1, bottom))
    head_widths = [spans[y][2] for y in range(head_lo, head_hi) if spans[y] is not None]
    head_max_w = max(head_widths) if head_widths else box_w * 0.45

    n_lo = int(np.clip(round(top + 0.26 * box_h), top, bottom - 1))
    n_hi = int(np.clip(round(top + 0.43 * box_h), n_lo + 1, bottom))
    neck_y = None
    neck_min_w = 1e9
    for y in range(n_lo, n_hi):
        sp = spans[y]
        if sp is not None and sp[2] < neck_min_w:
            neck_min_w = sp[2]
            neck_y = y

    # Accept the silhouette minimum only if it is a genuine interior pinch (not stuck at n_lo
    # and meaningfully narrower than the head above it — otherwise hair or a tight bust crop is masking the neck!)
    aspect_h_over_w = box_h / max(1, box_w)
    default_neck_frac = 0.33 if aspect_h_over_w >= 1.35 else 0.36
    if neck_y is None or neck_y <= n_lo + 1 or neck_min_w > head_max_w * 0.90:
        # For head-and-shoulders portraits / ID photos where the head spans the top 55-70%
        # and shoulders widen sharply below it, locate the shoulder expansion inflection
        # instead of putting the neck pivot across the middle of the face.
        lower_lo = int(np.clip(round(top + 0.62 * box_h), top, bottom - 1))
        lower_widths = [spans[y][2] for y in range(lower_lo, bottom) if spans[y] is not None]
        lower_max_w = max(lower_widths) if lower_widths else box_w
        inflection_y = None
        if lower_max_w > head_max_w * 1.15:
            scan_lo = int(np.clip(round(top + 0.30 * box_h), top, bottom - 2))
            scan_hi = int(np.clip(round(top + 0.80 * box_h), scan_lo + 1, bottom - 1))
            thresh = head_max_w + 0.38 * (lower_max_w - head_max_w)
            for y in range(scan_lo, scan_hi):
                sp = spans[y]
                if sp is not None and sp[2] >= thresh:
                    inflection_y = max(scan_lo, y - max(1, int(round(0.03 * box_h))))
                    break
        if inflection_y is not None:
            neck_y = int(np.clip(inflection_y, top + int(round(0.28 * box_h)), top + int(round(0.76 * box_h))))
        else:
            neck_y = int(np.clip(round(top + default_neck_frac * box_h), top + 2, bottom - 2))

    _, neck_sp = span_at((neck_y - top) / box_h)
    neck_x = neck_sp[3] / w
    neck_yn = neck_y / h

    # 2. Head crown & head center
    head_y, head_sp = span_at(0.10)
    head_x = head_sp[3] / w
    head_yn = max(top / h + 0.04, head_y / h)

    # 3. Torso root near lower chest/bottom of portrait (~90% of portrait height so bust pivots stably)
    torso_frac = 0.92 if (neck_y - top) / box_h >= 0.50 else 0.84
    torso_y, torso_sp = span_at(torso_frac)
    torso_x = torso_sp[3] / w
    torso_yn = min(0.96, torso_y / h)

    # 4. Shoulder row: slightly below neck where width expands strongly
    sh_y_target = min(0.90, neck_yn + 0.10 * (box_h / h))
    _, sh_sp = span_at(min(0.68, (sh_y_target * h - top) / box_h))
    sh_l, sh_r = sh_sp[0] / w, sh_sp[1] / w
    sh_span = max(0.08, sh_r - sh_l)

    # Mid-arm and lower-arm rows for arm tips
    elb_y_n = min(0.88, sh_y_target + 0.20 * (box_h / h))
    _, elb_sp = span_at(min(0.84, (elb_y_n * h - top) / box_h))
    elb_l, elb_r = elb_sp[0] / w, elb_sp[1] / w

    wri_y_n = min(0.95, sh_y_target + 0.36 * (box_h / h))
    _, wri_sp = span_at(min(0.94, (wri_y_n * h - top) / box_h))
    wri_l, wri_r = wri_sp[0] / w, wri_sp[1] / w

    def pt(x, y):
        return [round(float(np.clip(x, 0.02, 0.98)), 5), round(float(np.clip(y, 0.02, 0.98)), 5)]

    bones = rig["bones"]
    if "body" in bones:
        bones["body"]["start"] = pt(torso_x, torso_yn)
        bones["body"]["end"] = pt(neck_x, neck_yn)
    if "head" in bones:
        bones["head"]["start"] = pt(neck_x, neck_yn)
        bones["head"]["end"] = pt(head_x, head_yn)
    if "arm_far" in bones:
        # Left shoulder sits comfortably INSIDE the silhouette (20% inward from left outer edge)
        al_start = pt(sh_l + 0.20 * sh_span, sh_y_target)
        al_end = pt(elb_l + 0.16 * max(0.06, elb_r - elb_l), wri_y_n)
        bones["arm_far"]["start"] = al_start
        bones["arm_far"]["end"] = al_end
    if "arm" in bones:
        ar_sh = pt(sh_r - 0.20 * sh_span, sh_y_target)
        ar_elb = pt(elb_r - 0.18 * max(0.06, elb_r - elb_l), elb_y_n)
        bones["arm"]["start"] = ar_sh
        bones["arm"]["end"] = ar_elb
        if "forearm" in bones:
            ar_wri = pt(wri_r - 0.22 * max(0.06, wri_r - wri_l), wri_y_n)
            bones["forearm"]["start"] = ar_elb
            bones["forearm"]["end"] = ar_wri
            if "hand" in bones:
                ar_tip = pt(wri_r - 0.26 * max(0.06, wri_r - wri_l), min(0.97, wri_y_n + 0.06))
                bones["hand"]["start"] = ar_wri
                bones["hand"]["end"] = ar_tip


def _fit_full_body_anatomy(pixels, bounds, size, rig):
    """Contour- and component-based full-body human skeleton fitting.

    Works accurately across arbitrary cartoon proportions (3.5-head chibi through 6-head anime)
    by scanning actual silhouette widths and horizontal connected components (arms, torso, legs)
    instead of stretching a single hardcoded side-view template.
    """
    l, top, r, bottom = bounds
    w, h = size
    box_h = max(1, bottom - top)
    box_w = max(1, r - l)
    spans = _row_spans(pixels)

    def pt(x, y):
        return [round(float(np.clip(x, 0.02, 0.98)), 5), round(float(np.clip(y, 0.02, 0.98)), 5)]

    def span_at_frac(frac_y):
        y = int(np.clip(round(top + frac_y * box_h), top, bottom - 1))
        for dy in (0, -1, 1, -2, 2, -4, 4):
            yy = int(np.clip(y + dy, top, bottom - 1))
            if spans[yy] is not None:
                return yy, spans[yy]
        return y, (l, r, box_w, 0.5 * (l + r))

    # 1. Head width and neck / shoulder shelf discovery
    head_lo = int(np.clip(round(top + 0.04 * box_h), top, bottom - 1))
    head_hi = int(np.clip(round(top + 0.16 * box_h), head_lo + 1, bottom))
    head_rows = [(y, spans[y]) for y in range(head_lo, head_hi) if spans[y] is not None]
    head_max_y, head_max_sp = max(head_rows, key=lambda it: it[1][2]) if head_rows else (head_lo, (l, r, box_w * 0.4, 0.5 * (l + r)))
    head_max_w = float(head_max_sp[2])
    head_cx = float(np.median([sp[3] for _, sp in head_rows])) if head_rows else 0.5 * (l + r)

    # Scan below head_max_y for either a clear neck pinch OR sharp shoulder expansion
    sh_scan_lo = max(head_max_y + 2, int(round(top + 0.14 * box_h)))
    sh_scan_hi = int(np.clip(round(top + 0.36 * box_h), sh_scan_lo + 2, bottom - 1))

    # Compute smoothed row widths in [sh_scan_lo .. sh_scan_hi]
    widths_map = {}
    for y in range(sh_scan_lo, sh_scan_hi + 1):
        if spans[y] is not None:
            widths_map[y] = float(spans[y][2])

    neck_y = None
    shoulder_y = None
    if widths_map:
        ys_sorted = sorted(widths_map.keys())
        # Look for true narrow neck pinch before widening into shoulders
        min_y = min(ys_sorted, key=lambda yy: widths_map[yy])
        # Check if width meaningfully widens below min_y (shoulders!)
        below_min = [widths_map[yy] for yy in ys_sorted if yy > min_y]
        if below_min and max(below_min) >= widths_map[min_y] * 1.18 and widths_map[min_y] <= head_max_w * 0.92:
            neck_y = min_y
            # Shoulder shelf is the first row below neck_y reaching >= 82% of peak shoulder width
            peak_sh = max(below_min)
            for yy in ys_sorted:
                if yy > neck_y and widths_map[yy] >= neck_y * 0 + (widths_map[neck_y] + 0.65 * (peak_sh - widths_map[neck_y])):
                    shoulder_y = yy
                    break
        else:
            # Hair likely fills the neck valley: detect sharpest positive width jump (shoulder shelf)
            best_jump = -1e9
            best_jump_y = None
            step = max(2, int(round(0.025 * box_h)))
            for yy in ys_sorted:
                if yy - step in widths_map and yy + step in widths_map:
                    jump = widths_map[yy + step] - widths_map[yy - step]
                    if jump > best_jump:
                        best_jump = jump
                        best_jump_y = yy
            if best_jump_y is not None and best_jump > box_w * 0.08:
                shoulder_y = min(sh_scan_hi, best_jump_y + step)
                neck_y = max(head_max_y + 2, best_jump_y - max(1, step // 2))

    # Proportion-aware anatomical fallback (tall 5-6 head figures have higher neck than 3-head chibi)
    aspect_hw = box_h / max(1.0, float(box_w))
    fallback_neck_frac = 0.20 if aspect_hw >= 2.35 else (0.24 if aspect_hw >= 1.85 else 0.29)
    if neck_y is None:
        neck_y = int(round(top + fallback_neck_frac * box_h))
    if shoulder_y is None or shoulder_y <= neck_y:
        shoulder_y = int(round(neck_y + 0.045 * box_h))
    neck_y = int(np.clip(neck_y, top + int(0.13 * box_h), top + int(0.34 * box_h)))
    shoulder_y = int(np.clip(shoulder_y, neck_y + 2, top + int(0.40 * box_h)))

    # 2. Scan for 3-segment arm|torso|arm rows AND 2-segment left_leg|right_leg rows
    min_limb_w = max(2, int(round(box_w * 0.045)))
    arm_lo = shoulder_y + max(2, int(round(0.03 * box_h)))
    arm_hi = int(np.clip(round(top + 0.64 * box_h), arm_lo + 4, bottom - 1))
    left_arm_pts = []
    right_arm_pts = []
    torso_centers = []
    torso_edges = []

    for y in range(arm_lo, arm_hi):
        segs = [g for g in runs(np.flatnonzero(pixels[y])) if len(g) >= min_limb_w]
        if len(segs) >= 3:
            # Leftmost = viewer-left arm, middle = torso, rightmost = viewer-right arm
            la, mid, ra = segs[0], segs[len(segs) // 2], segs[-1]
            if float(np.median(la)) < float(np.median(mid)) < float(np.median(ra)):
                left_arm_pts.append((float(np.median(la)), float(y)))
                right_arm_pts.append((float(np.median(ra)), float(y)))
                torso_centers.append(float(np.median(mid)))
                torso_edges.append((float(mid[0]), float(mid[-1]), float(y)))
        elif len(segs) == 1 and y <= int(top + 0.48 * box_h):
            torso_centers.append(float(np.median(segs[0])))

    cx_body = float(np.median(torso_centers)) if torso_centers else head_cx
    cx_neck = float(spans[neck_y][3]) if spans[neck_y] is not None else cx_body
    # Blend neck x toward body axis so long asymmetric hair doesn't pull spine off-center
    cx_neck = 0.65 * cx_body + 0.35 * cx_neck

    # 3. Crotch / leg-split discovery (scan 0.46 .. 0.92), filtering out outer hanging hands!
    leg_lo = int(np.clip(round(top + 0.46 * box_h), shoulder_y + 6, bottom - 4))
    leg_hi = int(np.clip(round(bottom - 0.03 * box_h), leg_lo + 4, bottom))
    max_leg_offset = max(6.0, box_w * 0.34)
    two_leg_rows = {}
    for y in range(leg_lo, leg_hi):
        segs = [g for g in runs(np.flatnonzero(pixels[y])) if len(g) >= min_limb_w]
        # Exclude outer hanging hands/sleeves above y=0.66 by keeping segments near body centerline
        if y < int(top + 0.66 * box_h) and len(segs) >= 3:
            segs = [g for g in segs if abs(float(np.median(g)) - cx_body) <= max_leg_offset]
        elif y < int(top + 0.66 * box_h) and len(segs) == 2:
            # Guard against 1 torso + 1 hanging hand masquerading as 2 legs
            segs = [g for g in segs if abs(float(np.median(g)) - cx_body) <= max_leg_offset]
        if len(segs) >= 2:
            # Pick the pair closest to straddling cx_body
            left_cands = [g for g in segs if float(np.median(g)) <= cx_body + 2.0]
            right_cands = [g for g in segs if float(np.median(g)) >= cx_body - 2.0]
            if left_cands and right_cands:
                lg = max(left_cands, key=lambda g: len(g))
                rg = max(right_cands, key=lambda g: len(g))
                lx, rx = float(np.median(lg)), float(np.median(rg))
                if rx - lx >= max(4.0, box_w * 0.10):
                    two_leg_rows[y] = (lx, rx)

    # Highest sustained 2-leg row gives actual crotch split
    crotch_y = None
    for y in sorted(two_leg_rows.keys()):
        if (y + 1) in two_leg_rows and (y + 2) in two_leg_rows:
            crotch_y = y
            break

    # Pelvis sits right above crotch split (or anatomical ~0.49-0.53 of height if trousers touch near thighs)
    default_pelvis_frac = 0.49 if aspect_hw >= 2.2 else 0.54
    if crotch_y is not None and (crotch_y - top) / box_h <= 0.64:
        pelvis_y = int(round(crotch_y - 0.012 * box_h))
    else:
        pelvis_y = int(round(top + default_pelvis_frac * box_h))
    pelvis_y = int(np.clip(pelvis_y, shoulder_y + int(0.18 * box_h), top + int(0.61 * box_h)))

    # Compute true lower-body center from hips/legs (excluding hanging hands!)
    cx_pelvis = cx_body
    if two_leg_rows:
        leg_mids = [0.5 * (lx + rx) for lx, rx in two_leg_rows.values()]
        cx_pelvis = 0.55 * cx_body + 0.45 * float(np.median(leg_mids))

    # 4. Left & right leg centerlines (hip -> knee -> ankle, placing ankle above the shoe sole!)
    ankle_y = int(np.clip(round(bottom - 0.075 * box_h), pelvis_y + 10, bottom - 4))
    hip_y = int(np.clip(round(pelvis_y + 0.025 * box_h), pelvis_y + 1, ankle_y - 6))
    knee_y = int(round(0.5 * (hip_y + ankle_y)))

    def leg_x_pair(target_y):
        for dy in (0, -1, 1, -2, 2, -4, 4, -6, 6):
            yy = int(np.clip(target_y + dy, leg_lo, bottom - 1))
            if yy in two_leg_rows:
                return two_leg_rows[yy]
        # Fallback when trousers touch tightly at upper thigh: split inner hip pixels cleanly at cx_pelvis!
        xs = np.flatnonzero(pixels[int(np.clip(target_y, top, bottom - 1))])
        xs = xs[np.abs(xs - cx_pelvis) <= max_leg_offset]
        lxs = xs[xs < cx_pelvis]
        rxs = xs[xs >= cx_pelvis]
        if len(lxs) >= 2 and len(rxs) >= 2:
            return float(np.median(lxs)), float(np.median(rxs))
        half = max(3.0, box_w * 0.14)
        return cx_pelvis - half, cx_pelvis + half

    knee_lx, knee_rx = leg_x_pair(knee_y)
    ankle_lx, ankle_rx = leg_x_pair(ankle_y)
    hip_lx, hip_rx = leg_x_pair(hip_y)

    # Anchor hips tightly to true pelvis width (centered on cx_pelvis, matching upper thighs, never out to hands!)
    hip_half_ref = max(3.5, min(box_w * 0.16, 0.5 * (knee_rx - knee_lx) * 0.92))
    hip_lx = float(np.clip(hip_lx, cx_pelvis - hip_half_ref * 1.15, cx_pelvis - max(2.5, hip_half_ref * 0.65)))
    hip_rx = float(np.clip(hip_rx, cx_pelvis + max(2.5, hip_half_ref * 0.65), cx_pelvis + hip_half_ref * 1.15))

    # 5. Left & right arm centerlines (shoulder -> elbow -> wrist -> hand)
    _, sh_sp = span_at_frac((shoulder_y - top) / box_h)
    if torso_edges:
        top_edges = sorted(torso_edges, key=lambda t: t[2])[:max(3, len(torso_edges) // 3)]
        t_left = float(np.median([t[0] for t in top_edges]))
        t_right = float(np.median([t[1] for t in top_edges]))
        sh_lx = max(float(sh_sp[0]) + 0.08 * float(sh_sp[2]), t_left - 0.03 * box_w)
        sh_rx = min(float(sh_sp[1]) - 0.08 * float(sh_sp[2]), t_right + 0.03 * box_w)
    else:
        sh_lx = float(sh_sp[0]) + 0.15 * float(sh_sp[2])
        sh_rx = float(sh_sp[1]) - 0.15 * float(sh_sp[2])
    sh_y_pt = float(shoulder_y + 0.015 * box_h)

    def sample_arm_chain(arm_pts, sh_x, side_sign):
        # Strictly monotonic y from shoulder -> elbow -> wrist -> hand tip!
        if len(arm_pts) >= 4:
            arm_pts_sorted = sorted(arm_pts, key=lambda p: p[1])
            y_bot_a = max(arm_pts_sorted[-1][1], sh_y_pt + max(12.0, (pelvis_y - shoulder_y) * 0.95))
        else:
            arm_pts_sorted = []
            y_bot_a = sh_y_pt + max(12.0, (pelvis_y - shoulder_y) * 1.12)

        span_a = max(12.0, y_bot_a - sh_y_pt)
        elb_y = sh_y_pt + 0.44 * span_a
        wri_y = sh_y_pt + 0.78 * span_a
        tip_y = sh_y_pt + 0.94 * span_a

        def x_at_y(ty, default_inset):
            # 1) Use exact observed separated arm segment near ty if available
            near = [p[0] for p in arm_pts_sorted if abs(p[1] - ty) <= max(3.5, 0.08 * span_a)]
            if near:
                return float(np.median(near))
            # 2) Otherwise interpolate smoothly between shoulder and observed lower-arm/hand points
            if arm_pts_sorted:
                low_pts = arm_pts_sorted[-max(2, len(arm_pts_sorted) // 3):]
                end_x = float(np.median([p[0] for p in low_pts]))
                end_y = float(np.median([p[1] for p in low_pts]))
                if end_y > sh_y_pt + 4.0:
                    alpha_t = float(np.clip((ty - sh_y_pt) / (end_y - sh_y_pt), 0.0, 1.0))
                    return sh_x + alpha_t * (end_x - sh_x)
            # 3) Silhouette outer edge inset fallback
            _, sp = span_at_frac((ty - top) / box_h)
            if side_sign < 0:
                return float(sp[0]) + default_inset * float(sp[2])
            return float(sp[1]) - default_inset * float(sp[2])

        elb_x = x_at_y(elb_y, 0.12)
        wri_x = x_at_y(wri_y, 0.10)
        tip_x = x_at_y(tip_y, 0.08)
        # Keep hand extending monotonically outward along forearm direction (never doubling back!)
        if side_sign > 0 and tip_x < wri_x:
            tip_x = min(float(r) - 2.0, wri_x + max(3.0, 0.22 * abs(wri_x - elb_x)))
        elif side_sign < 0 and tip_x > wri_x:
            tip_x = max(float(l) + 2.0, wri_x - max(3.0, 0.22 * abs(wri_x - elb_x)))
        return (sh_x, sh_y_pt), (elb_x, elb_y), (wri_x, wri_y), (tip_x, tip_y)

    la_sh, la_elb, la_wri, la_tip = sample_arm_chain(left_arm_pts, sh_lx, -1)
    ra_sh, ra_elb, ra_wri, ra_tip = sample_arm_chain(right_arm_pts, sh_rx, +1)

    # 6. Write all 10 normalized bones cleanly
    bones = rig["bones"]
    crown_y = top + 0.05 * box_h
    if "body" in bones:
        bones["body"]["start"] = pt(cx_pelvis / w, pelvis_y / h)
        bones["body"]["end"] = pt(cx_neck / w, neck_y / h)
    if "head" in bones:
        bones["head"]["start"] = pt(cx_neck / w, neck_y / h)
        bones["head"]["end"] = pt(head_cx / w, crown_y / h)
    if "arm_far" in bones:
        bones["arm_far"]["start"] = pt(la_sh[0] / w, la_sh[1] / h)
        bones["arm_far"]["end"] = pt(la_wri[0] / w, la_wri[1] / h)
    if "arm" in bones:
        bones["arm"]["start"] = pt(ra_sh[0] / w, ra_sh[1] / h)
        bones["arm"]["end"] = pt(ra_elb[0] / w, ra_elb[1] / h)
    if "forearm" in bones:
        bones["forearm"]["start"] = pt(ra_elb[0] / w, ra_elb[1] / h)
        bones["forearm"]["end"] = pt(ra_wri[0] / w, ra_wri[1] / h)
    if "hand" in bones:
        bones["hand"]["start"] = pt(ra_wri[0] / w, ra_wri[1] / h)
        bones["hand"]["end"] = pt(ra_tip[0] / w, ra_tip[1] / h)
    if "hind" in bones:
        bones["hind"]["start"] = pt(hip_lx / w, hip_y / h)
        bones["hind"]["end"] = pt(knee_lx / w, knee_y / h)
    if "hind_shin" in bones:
        bones["hind_shin"]["start"] = pt(knee_lx / w, knee_y / h)
        bones["hind_shin"]["end"] = pt(ankle_lx / w, ankle_y / h)
    if "fore" in bones:
        bones["fore"]["start"] = pt(hip_rx / w, hip_y / h)
        bones["fore"]["end"] = pt(knee_rx / w, knee_y / h)
    if "fore_shin" in bones:
        bones["fore_shin"]["start"] = pt(knee_rx / w, knee_y / h)
        bones["fore_shin"]["end"] = pt(ankle_rx / w, ankle_y / h)

    return {
        "neck_y_norm": round(neck_y / h, 3),
        "shoulder_y_norm": round(shoulder_y / h, 3),
        "pelvis_y_norm": round(pelvis_y / h, 3),
        "crotch_y_norm": round(crotch_y / h, 3) if crotch_y is not None else None,
        "separated_arm_rows": len(left_arm_pts),
        "separated_leg_rows": len(two_leg_rows),
    }


def _snap_joints_into_silhouette(pixels, size, rig):
    """Pull any bone pivot/tip that landed outside the opaque silhouette cleanly inside.
    Preserves parent->child chain continuity and minimum non-zero bone length.
    """
    h, w = pixels.shape
    eroded = ndimage.binary_erosion(pixels, iterations=2)
    target_mask = eroded if eroded.any() else pixels
    if not target_mask.any():
        return []
    dist, indices = ndimage.distance_transform_edt(~target_mask, return_indices=True)
    max_air_px = max(2.0, 0.015 * min(w, h))

    snapped = []
    # Map exact shared joint tuples so parent.end and child.start move together!
    joint_map = {}

    def snap_pt(pt):
        key = (round(pt[0], 5), round(pt[1], 5))
        if key in joint_map:
            return joint_map[key]
        px = int(np.clip(round(pt[0] * (w - 1)), 0, w - 1))
        py = int(np.clip(round(pt[1] * (h - 1)), 0, h - 1))
        if dist[py, px] > max_air_px:
            ny = int(indices[0, py, px])
            nx = int(indices[1, py, px])
            out = [round(float(np.clip(nx / max(1, w - 1), 0.01, 0.99)), 5),
                   round(float(np.clip(ny / max(1, h - 1), 0.01, 0.99)), 5)]
            joint_map[key] = out
            return out
        joint_map[key] = list(pt)
        return list(pt)

    for bname, b in rig["bones"].items():
        new_start = snap_pt(b["start"])
        new_end = snap_pt(b["end"])
        # Never collapse a bone to zero length
        if np.hypot(new_end[0] - new_start[0], new_end[1] - new_start[1]) >= 0.025:
            if new_start != b["start"] or new_end != b["end"]:
                snapped.append(bname)
            b["start"] = new_start
            b["end"] = new_end
        elif new_start != b["start"]:
            # Shift entire bone by same delta to preserve bone length
            dx, dy = new_start[0] - b["start"][0], new_start[1] - b["start"][1]
            cand_end = [round(float(np.clip(b["end"][0] + dx, 0.01, 0.99)), 5),
                        round(float(np.clip(b["end"][1] + dy, 0.01, 0.99)), 5)]
            if np.hypot(cand_end[0] - new_start[0], cand_end[1] - new_start[1]) >= 0.025:
                b["start"] = new_start
                b["end"] = cand_end
                snapped.append(bname)
    return snapped


def detect_facing_from_alpha(alpha) -> str:
    """Detect whether a full-body silhouette is front-facing ('front') or side-profile ('side').

    Measures horizontal mirror symmetry (IoU between the cropped silhouette and its horizontal flip,
    both bounding-box centered and torso-midline centered) and checks whether arms/shoulders spread
    symmetrically around the vertical midline.
    """
    if isinstance(alpha, Image.Image):
        arr = np.asarray(alpha.getchannel("A") if alpha.mode == "RGBA" else alpha.convert("L"))
    else:
        arr = np.asarray(alpha)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    mask = arr > (0 if arr.dtype == np.bool_ else 80)
    ys, xs = np.where(mask)
    if len(xs) < 16:
        return "side"
    crop = mask[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    h, w = crop.shape
    if h < 12 or w < 6:
        return "side"

    box_iou = float((crop & crop[:, ::-1]).sum()) / max(1, int((crop | crop[:, ::-1]).sum()))

    mid_lo = int(round(0.18 * h))
    mid_hi = max(mid_lo + 1, int(round(0.60 * h)))
    mids = []
    for y in range(mid_lo, mid_hi):
        rxs = np.flatnonzero(crop[y])
        if len(rxs) >= 2:
            mids.append(0.5 * (int(rxs[0]) + int(rxs[-1])))
    cx = float(np.median(mids)) if mids else 0.5 * w

    pad_w = max(w, int(round(2.0 * max(cx, w - 1 - cx))) + 2)
    centered = np.zeros((h, pad_w), dtype=bool)
    dx = int(round(0.5 * pad_w - cx))
    x0, sx0 = max(0, dx), max(0, -dx)
    cw = min(w - sx0, pad_w - x0)
    if cw > 0:
        centered[:, x0:x0 + cw] = crop[:, sx0:sx0 + cw]
    center_iou = float((centered & centered[:, ::-1]).sum()) / max(1, int((centered | centered[:, ::-1]).sum()))
    sym_iou = max(box_iou, center_iou)
    if sym_iou < 0.68:
        return "side"

    # Verify symmetric arm / shoulder spread around the midline so narrow side profiles aren't misread.
    min_limb = max(2, int(round(w * 0.04)))
    sym_arm_rows = 0
    for y in range(int(round(0.24 * h)), int(round(0.64 * h))):
        segs = [g for g in runs(np.flatnonzero(crop[y])) if len(g) >= min_limb]
        if len(segs) >= 3:
            ld = cx - float(np.median(segs[0]))
            rd = float(np.median(segs[-1])) - cx
            if ld > 0 and rd > 0 and min(ld, rd) / max(ld, rd) >= 0.55:
                sym_arm_rows += 1

    def _band_width_and_balance(frac_a, frac_b):
        ws, ls, rs = [], [], []
        y_a = int(round(frac_a * h))
        y_b = max(y_a + 1, int(round(frac_b * h)))
        for y in range(y_a, min(h, y_b)):
            rxs = np.flatnonzero(crop[y])
            if len(rxs) >= 2:
                ws.append(int(rxs[-1]) - int(rxs[0]) + 1)
                ls.append(max(0.0, cx - float(rxs[0])))
                rs.append(max(0.0, float(rxs[-1]) - cx))
        if not ws:
            return 0.0, 0.0
        ml, mr = float(np.median(ls)), float(np.median(rs))
        return float(np.median(ws)), min(ml, mr) / max(1e-6, max(ml, mr))

    head_w, _ = _band_width_and_balance(0.05, 0.18)
    sh_w, sh_bal = _band_width_and_balance(0.24, 0.44)
    has_sym_arms = sym_arm_rows >= max(4, int(round(0.045 * h)))
    has_broad_sym_shoulders = (sh_w >= head_w * 1.10) and (sh_bal >= 0.68)
    return "front" if (has_sym_arms or has_broad_sym_shoulders) else "side"


def measure_rig_silhouette_alignment(alpha, rig):
    """Measure how accurately rig pivots sit inside the visible character silhouette."""
    pixels = np.asarray(alpha) > 40
    h, w = pixels.shape
    if not pixels.any():
        return {"joints_inside_ratio": 0.0, "floating_bones": list(rig["bones"].keys())}
    dist = ndimage.distance_transform_edt(~pixels)
    tol_px = max(3.0, 0.03 * min(w, h))
    inside_count = 0
    floating = []
    bones = rig.get("bones") or {}
    for bname, b in bones.items():
        sx = int(np.clip(round(b["start"][0] * (w - 1)), 0, w - 1))
        sy = int(np.clip(round(b["start"][1] * (h - 1)), 0, h - 1))
        if dist[sy, sx] <= tol_px:
            inside_count += 1
        else:
            floating.append({"bone": bname, "start": b["start"], "air_dist_norm": round(float(dist[sy, sx] / min(w, h)), 3)})
    ratio = round(inside_count / max(1, len(bones)), 3)
    return {"joints_inside_ratio": ratio, "floating_bones": floating}


def _fit_human_dwpose(rgba, pixels, bounds, size, rig):
    """Fit human full-body or upper-body rig joints using DWPose-133 visual keypoints.

    Returns a metadata dict on success, or None to fall back to silhouette geometry.
    """
    try:
        from . import rgba_pipeline
    except Exception:
        return None
    try:
        # Render on a slightly larger canvas if tiny so DWPose gets crisp limbs
        rw, rh = rgba.size
        det_im = rgba
        if max(rw, rh) < 320:
            scale = 384.0 / max(1, max(rw, rh))
            det_im = rgba.resize((max(1, round(rw * scale)), max(1, round(rh * scale))), Image.Resampling.LANCZOS)
        det = rgba_pipeline.detect_pose_keypoints(det_im, backend="rtmlib")
    except Exception:
        return None
    if not isinstance(det, dict) or det.get("backend") != "rtmlib:dwpose-133":
        return None
    kpts = det.get("keypoints")
    scores = det.get("scores")
    if not kpts or len(kpts) < 17:
        return None

    dw, dh = det_im.size
    def kp(idx):
        x, y = float(kpts[idx][0]) / max(1, dw), float(kpts[idx][1]) / max(1, dh)
        sc = float(scores[idx]) if scores is not None and idx < len(scores) else (float(kpts[idx][2]) if len(kpts[idx]) > 2 else 1.0)
        return x, y, sc

    nose = kp(0)
    l_sh, r_sh = kp(5), kp(6)
    l_el, r_el = kp(7), kp(8)
    l_wr, r_wr = kp(9), kp(10)
    l_hip, r_hip = kp(11), kp(12)
    l_kn, r_kn = kp(13), kp(14)
    l_an, r_an = kp(15), kp(16)

    is_upper = rig.get("framing") == "upper-body"
    req = [nose, l_sh, r_sh] if is_upper else [nose, l_sh, r_sh, l_hip, r_hip, l_kn, r_kn, l_an, r_an]
    if any(p[2] < 0.45 for p in req):
        return None

    def pt(x, y):
        return [round(float(np.clip(x, 0.01, 0.99)), 5), round(float(np.clip(y, 0.01, 0.99)), 5)]

    w, h = size
    l_b, top_b, r_b, bot_b = bounds
    top_norm = top_b / max(1, h)
    bot_norm = bot_b / max(1, h)

    sh_cx = 0.5 * (l_sh[0] + r_sh[0])
    sh_cy = 0.5 * (l_sh[1] + r_sh[1])
    neck_x = sh_cx
    neck_y = sh_cy - 0.14 * max(0.02, sh_cy - nose[1])
    head_top_y = max(top_norm + 0.015, nose[1] - 0.65 * max(0.04, neck_y - nose[1]))

    bones = rig["bones"]
    if is_upper:
        torso_bot_y = min(0.98, bot_norm - 0.02)
        if "body" in bones:
            bones["body"]["start"] = pt(neck_x, torso_bot_y)
            bones["body"]["end"] = pt(neck_x, neck_y)
        if "head" in bones:
            bones["head"]["start"] = pt(neck_x, neck_y)
            bones["head"]["end"] = pt(nose[0], head_top_y)
        if "hair_back" in bones:
            bones["hair_back"]["start"] = pt(neck_x, 0.5 * (neck_y + head_top_y))
            bones["hair_back"]["end"] = pt(neck_x, min(0.95, sh_cy + 0.10))
        return {"source": "dwpose-133", "upper_body": True}

    pelvis_x = 0.5 * (l_hip[0] + r_hip[0])
    pelvis_y = 0.5 * (l_hip[1] + r_hip[1])

    # Foot bottom extension: anchor shin end near sole of shoe so shoes stay attached
    def foot_end(an_x, an_y):
        col = int(np.clip(round(an_x * w), 0, w - 1))
        band_x0 = max(0, col - max(2, int(w * 0.04)))
        band_x1 = min(w, col + max(3, int(w * 0.04)))
        ys = np.flatnonzero(pixels[:, band_x0:band_x1].any(axis=1))
        if len(ys):
            sole_y = min(bot_norm, (int(ys.max()) - 1) / max(1, h))
            return pt(an_x, max(an_y, sole_y - 0.01))
        return pt(an_x, min(0.98, an_y + 0.04))

    # Screen-right arm = DWPose left arm (l_sh -> l_el -> l_wr) if l_sh.x >= r_sh.x
    if l_sh[0] >= r_sh[0]:
        ra_sh, ra_el, ra_wr = l_sh, l_el, l_wr
        la_sh, la_el, la_wr = r_sh, r_el, r_wr
        rl_hip, rl_kn, rl_an = l_hip, l_kn, l_an
        ll_hip, ll_kn, ll_an = r_hip, r_kn, r_an
    else:
        ra_sh, ra_el, ra_wr = r_sh, r_el, r_wr
        la_sh, la_el, la_wr = l_sh, l_el, l_wr
        rl_hip, rl_kn, rl_an = r_hip, r_kn, r_an
        ll_hip, ll_kn, ll_an = l_hip, l_kn, l_an

    if "body" in bones:
        bones["body"]["start"] = pt(pelvis_x, pelvis_y)
        bones["body"]["end"] = pt(neck_x, neck_y)
    if "head" in bones:
        bones["head"]["start"] = pt(neck_x, neck_y)
        bones["head"]["end"] = pt(nose[0], head_top_y)
    if "hair_back" in bones:
        bones["hair_back"]["start"] = pt(neck_x, 0.5 * (neck_y + head_top_y))
        bones["hair_back"]["end"] = pt(neck_x, min(pelvis_y, sh_cy + 0.08))

    # Right arm chain (arm -> forearm -> hand)
    if ra_el[2] >= 0.40 and ra_wr[2] >= 0.40:
        dx = ra_wr[0] - ra_el[0]
        dy = ra_wr[1] - ra_el[1]
        hand_tip = pt(ra_wr[0] + dx * 0.35, ra_wr[1] + dy * 0.35)
        if "arm" in bones:
            bones["arm"]["start"] = pt(ra_sh[0], ra_sh[1])
            bones["arm"]["end"] = pt(ra_el[0], ra_el[1])
        if "forearm" in bones:
            bones["forearm"]["start"] = pt(ra_el[0], ra_el[1])
            bones["forearm"]["end"] = pt(ra_wr[0], ra_wr[1])
        if "hand" in bones:
            bones["hand"]["start"] = pt(ra_wr[0], ra_wr[1])
            bones["hand"]["end"] = hand_tip

    # Left arm (arm_far)
    if "arm_far" in bones and la_wr[2] >= 0.40:
        bones["arm_far"]["start"] = pt(la_sh[0], la_sh[1])
        bones["arm_far"]["end"] = pt(la_wr[0], la_wr[1])

    # Legs (hind = screen-left leg, fore = screen-right leg)
    if "hind" in bones:
        bones["hind"]["start"] = pt(ll_hip[0], ll_hip[1])
        bones["hind"]["end"] = pt(ll_kn[0], ll_kn[1])
    if "hind_shin" in bones:
        bones["hind_shin"]["start"] = pt(ll_kn[0], ll_kn[1])
        bones["hind_shin"]["end"] = foot_end(ll_an[0], ll_an[1])
    if "fore" in bones:
        bones["fore"]["start"] = pt(rl_hip[0], rl_hip[1])
        bones["fore"]["end"] = pt(rl_kn[0], rl_kn[1])
    if "fore_shin" in bones:
        bones["fore_shin"]["start"] = pt(rl_kn[0], rl_kn[1])
        bones["fore_shin"]["end"] = foot_end(rl_an[0], rl_an[1])

    return {
        "source": "dwpose-133",
        "min_score": round(min(p[2] for p in req), 3),
        "shoulders_dx": round(abs(l_sh[0] - r_sh[0]), 4),
        "ankles_dx": round(abs(l_an[0] - r_an[0]), 4),
    }


def _fit_alpha(alpha, size, rig, *, method, binding, manual=False, tagged=False, rgba=None):
    bounds = alpha.getbbox()
    if bounds is None:
        raise ValueError("Actor artwork has no visible pixels")
    report = {
        "method": method,
        "binding": binding,
        "visible_bounds_px": bounds,
        "sample_size_px": size,
        "foot_candidates": [],
        "notes": [],
    }
    if manual or tagged:
        if rig["kind"] == "human" and rig.get("framing") != "upper-body":
            if not manual and "facing" not in rig:
                rig["facing"] = detect_facing_from_alpha(alpha)
            if "facing" in rig:
                report["facing"] = rig["facing"]
        report["alignment"] = measure_rig_silhouette_alignment(alpha, rig)
        return report
    x0, y0, x1, y1 = np.array(bounds) / np.tile(size, 2)
    if np.asarray(alpha).min() == 255:
        report["notes"].append("Opaque canvas. Isolate the subject if the background moves with it.")

    pixels = np.asarray(alpha) > 120
    if rig["kind"] == "human" and rig.get("framing") == "upper-body":
        dw_meta = _fit_human_dwpose(rgba, pixels, bounds, size, rig) if rgba is not None else None
        if dw_meta is not None:
            report["method"] = "dwpose-133"
            report["anatomy"] = dw_meta
        else:
            _fit_upper_body_anatomy(pixels, bounds, size, rig)
        snapped = _snap_joints_into_silhouette(pixels, size, rig)
        if snapped:
            report["notes"].append(f"Snapped upper-body joints inside silhouette: {', '.join(snapped)}")
        report["alignment"] = measure_rig_silhouette_alignment(alpha, rig)
        return report

    if rig["kind"] == "human":
        if "facing" not in rig:
            rig["facing"] = detect_facing_from_alpha(alpha)
        report["facing"] = rig["facing"]
        dw_meta = _fit_human_dwpose(rgba, pixels, bounds, size, rig) if rgba is not None else None
        if dw_meta is not None:
            report["method"] = "dwpose-133"
            report["anatomy"] = dw_meta
            report["matched_feet"] = 2
            l, top, r, bottom = bounds
            band = pixels[max(top, bottom - max(2, int((bottom - top) * .045))):bottom]
            groups = [g for g in runs(np.flatnonzero(band.any(axis=0))) if len(g) >= max(2, (r - l) * .008)]
            report["foot_candidates"] = [round(float(np.median(g)) / size[0], 4) for g in groups]
        else:
            anat = _fit_full_body_anatomy(pixels, bounds, size, rig)
            report["anatomy"] = anat
            l, top, r, bottom = bounds
            band = pixels[max(top, bottom - max(2, int((bottom - top) * .045))):bottom]
            groups = [g for g in runs(np.flatnonzero(band.any(axis=0))) if len(g) >= max(2, (r - l) * .008)]
            report["foot_candidates"] = [round(float(np.median(g)) / size[0], 4) for g in groups]
            report["matched_feet"] = min(2, len(groups)) if anat["separated_leg_rows"] >= 3 else len(groups)
        snapped = _snap_joints_into_silhouette(pixels, size, rig)
        if snapped:
            report["notes"].append(f"Snapped full-body joints inside silhouette: {', '.join(snapped)}")
        report["alignment"] = measure_rig_silhouette_alignment(alpha, rig)
        return report

    # Map the reference pose's visible envelope onto the actual drawing's envelope.
    source = {"animal": (.03, .08, .94, .91), "human": (.20, .03, .79, .945), "object": (.13, .015, .86, .91)}[rig["kind"]]

    def project(p):
        x, y = p
        return [
            round(float(np.clip(x0 + (x - source[0]) * (x1 - x0) / (source[2] - source[0]), 0, 1)), 5),
            round(float(np.clip(y0 + (y - source[1]) * (y1 - y0) / (source[3] - source[1]), 0, 1)), 5),
        ]

    for bone in rig["bones"].values():
        for key in ("start", "end"):
            bone[key] = project(bone[key])
    if rig["kind"] == "object":
        snapped = _snap_joints_into_silhouette(pixels, size, rig)
        if snapped:
            report["notes"].append(f"Snapped object pivots inside silhouette: {', '.join(snapped)}")
        report["notes"].append("Check the hinge against the mechanism's physical axle.")
        report["alignment"] = measure_rig_silhouette_alignment(alpha, rig)
        return report

    l, top, r, bottom = bounds
    band = pixels[max(top, bottom - max(2, int((bottom - top) * .045))):bottom]
    groups = [g for g in runs(np.flatnonzero(band.any(axis=0))) if len(g) >= max(2, (r - l) * .008)]
    candidates = [float(np.median(g)) / size[0] for g in groups]
    report["foot_candidates"] = [round(x, 4) for x in candidates]
    legs = sorted((k for k in rig["bones"] if k.endswith("_shin")), key=lambda k: rig["bones"][k]["end"][0])
    # Fused or occluded feet must not all snap to the same blob.
    unused = candidates.copy()
    matched = 0
    tolerance = (.30 if len(legs) == len(candidates) else .14) * (x1 - x0)
    for name in legs:
        p = rig["bones"][name]["end"]
        nearest = min(unused, key=lambda x: abs(x - p[0]), default=None)
        if nearest is not None and abs(nearest - p[0]) < tolerance:
            p[0] = round(nearest, 5)
            unused.remove(nearest)
            matched += 1
    report["matched_feet"] = matched
    if matched < len(legs):
        report["notes"].append("Overlapping or lifted feet. Inspect the side-view pins in binding.html.")
    snapped = _snap_joints_into_silhouette(pixels, size, rig)
    if snapped:
        report["notes"].append(f"Snapped joints inside silhouette: {', '.join(snapped)}")
    report["alignment"] = measure_rig_silhouette_alignment(alpha, rig)
    return report


def fit(data, rig, matte_path=None, manual=False):
    root, size, matte = bound_image(data, 256, matte_path)
    art = raster(ET.tostring(root), *size)
    alpha = art.getchannel("A")
    if matte is not None:
        alpha = ImageChops.multiply(alpha, matte.resize(size))
    visible = [el for el in root if local(el.tag) not in STATIC]
    tagged = bool(visible) and all(el.get("data-bone") for el in visible)
    method = "manual" if manual else "named-layers" if tagged else "silhouette-fit"
    binding = "cutout-fk" if tagged else "weighted-mesh"
    return _fit_alpha(alpha, size, rig, method=method, binding=binding, manual=manual, tagged=tagged, rgba=art)


def fit_raster(raster_path, rig, manual=False):
    with Image.open(Path(raster_path)) as im:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        size = (max(1, round(256 * w / h)), 256)
        resized = rgba.resize(size, Image.Resampling.LANCZOS)
        alpha = resized.getchannel("A")
    method = "manual" if manual else "silhouette-fit"
    return _fit_alpha(alpha, size, rig, method=method, binding="weighted-mesh", manual=manual, tagged=False, rgba=resized)
