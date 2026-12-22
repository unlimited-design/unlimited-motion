"""Automatic and operator-guided partitions for touching stickers."""
import json
import time

import numpy as np
from PIL import Image


def _seam(cost, points, scale, radius=None):
    """Track white gaps or dark outlines near a rough polyline, one pixel per step."""
    h, w = cost.shape
    x, y = np.asarray(points, dtype=float).T * scale
    if not len(x) or np.any(np.diff(x) <= 0) or not np.isfinite([x, y]).all():
        raise ValueError("Invalid seam guide")
    guide = np.interp(np.arange(w), x, y)
    coarse = radius is not None
    radius = radius or max(3, round(min(h, w)*.018))
    offsets = np.arange(-radius, radius+1)
    rows = np.clip(np.rint(guide[:, None]).astype(int)+offsets, 0, h-1)
    scores = cost[rows, np.arange(w)[:, None]] + (.11 if coarse else .6)*(offsets/radius)**2
    back = np.zeros(scores.shape, dtype=int)
    step = 3 if coarse else 1
    for i in range(1, w):
        prev = np.pad(scores[i-1], step, constant_values=np.inf)
        choices = np.stack([prev[j:j+len(offsets)]+.024*abs(j-step) for j in range(2*step+1)])
        back[i] = choices.argmin(axis=0)-step
        scores[i] += choices.min(axis=0)
    j = scores[-1].argmin()
    path = np.empty(w, dtype=int)
    for i in reversed(range(w)):
        path[i] = rows[i, j]
        j += back[i, j]
    return path


def split_sheet(rgb, guides, limit):
    """Partition all foreground pixels exactly once, allowing overlapping crop boxes."""
    w, h = rgb.size
    scale = w / guides["width"]
    cuts = guides["cuts"]
    if len(cuts) != len(guides["rows"])+1 or not 2 <= sum(1+len(c) for c in cuts) <= limit:
        raise ValueError("Invalid sticker count")
    low = np.asarray(rgb).min(axis=2)
    cost = np.where(low > 234, 0., np.where(np.asarray(rgb).max(axis=2) < 100, .38, 1.))
    rows = [np.zeros(w, int)] + [_seam(cost, p, scale) for p in guides["rows"]] + [np.full(w, h)]
    labels = np.zeros((h, w), np.uint8)
    yy, xx = np.ogrid[:h, :w]
    boxes = []
    for top, bottom, separators in zip(rows, rows[1:], cuts):
        if np.any(top >= bottom):
            raise ValueError("Crossing row guides")
        band = (yy >= top) & (yy < bottom)
        left = np.zeros(h, int)
        # Vertical guides are given as (y, x).
        for right in [_seam(cost.T, p, scale) for p in separators]+[np.full(h, w)]:
            if np.any(left >= right):
                raise ValueError("Crossing column guides")
            mask = band & (xx >= left[:, None]) & (xx < right[:, None])
            ink = mask & (low < 225)
            y, x = np.nonzero(ink)
            if len(x) < w*h*.001:
                raise ValueError("Empty sticker region")
            idx = len(boxes)+1
            labels[mask] = idx
            pad = max(4, round(.006*w))
            boxes.append((max(0, int(x.min())-pad), max(0, int(y.min())-pad),
                          min(w, int(x.max())+pad+1), min(h, int(y.max())+pad+1), f"obj-{idx}"))
            left = right
    return boxes, Image.fromarray(labels)


def local_guides(path, report):
    folder = path.parent
    guide = folder / "seams.json"
    if (folder / "await-seams").exists():
        report("等待本任务的本地分隔线")
        for _ in range(900):
            if guide.exists():
                break
            time.sleep(1)
        else:
            raise ValueError("等待分隔线超时")
    if guide.exists():
        return json.loads(guide.read_text())


def _valleys(profile, spacing, threshold):
    """Find low-ink separators with substantial foreground on both sides."""
    smooth = np.convolve(profile, np.ones(7)/7, mode="same")
    candidates = []
    for i in range(spacing, len(profile)-spacing):
        if smooth[i] > smooth[i-3:i+4].min() or smooth[i] > .84:
            continue
        shoulder = min(smooth[i-spacing:i].max(), smooth[i:i+spacing].max())
        depth = float(shoulder-smooth[i])
        if depth >= threshold:
            candidates.append((depth, i))
    chosen = []
    for depth, i in sorted(candidates, reverse=True):
        if all(abs(i-j) >= spacing for j, _ in chosen):
            chosen.append((i, depth))
    return sorted(chosen)


def automatic_guides(rgb, limit):
    """Infer bands and variable column counts on a white sticker sheet."""
    w = 400
    h = round(rgb.height*w/rgb.width)
    if not 100 <= h <= 1600:
        return None
    preview = np.asarray(rgb.resize((w, h), Image.Resampling.BILINEAR))
    low = preview.min(axis=2)
    fg = low < 225
    if np.mean(np.concatenate((fg[0], fg[-1], fg[:, 0], fg[:, -1]))) > .08:
        return None
    ys, xs = np.where(fg)
    if len(xs) < w*h*.04:
        return None
    left, right = int(xs.min()), int(xs.max())+1
    top, end = int(ys.min()), int(ys.max())+1
    width, height = right-left, end-top
    if min(width, height) < 48:
        return None
    ink = fg[top:end, left:right]
    spacing = max(18, round(height*.125))
    rows = _valleys(ink.mean(1), spacing, .12)
    # Recover a weak separator hidden by overlaps in a very tall band.
    if len(rows) >= 2:
        candidates = _valleys(ink.mean(1), spacing, .035)
        for pos, strength in sorted(candidates, key=lambda r: -r[1])*2:
            edges = [0]+[y for y, _ in rows]+[height]
            i = int(np.searchsorted(edges, pos))
            a, b = edges[i-1:i+1]
            if min(pos-a, b-pos) >= spacing and b-a > 1.20*np.median(np.diff(edges)):
                rows.append((pos, strength))
                rows.sort()
    bounds = [top]+[top+i for i, _ in rows]+[end]
    bands = []
    for start, stop in zip(bounds, bounds[1:]):
        margin = round((stop-start)*.12)
        stripe = fg[start+margin:stop-margin, left:right]
        gap = max(16, round(min(width*.16, (stop-start)*.58)))
        valleys = _valleys(stripe.mean(0), gap, .13)
        bands.append([(left+i, depth) for i, depth in valleys])
    if len(bands) > 1 and not any(bands) and any(d < .4 for _, d in rows):
        return None
    if len(bands) == 1 and not any(d > .35 for _, d in bands[0]):
        return None
    # In a regular grid, a local notch may be occluded. Test missing boundaries
    # against the pitch of repeated, confidently detected columns.
    if len(bands) >= 3:
        counts = [len(b)+1 for b in bands]
        typical = max((n for n in counts if counts.count(n) >= 2), default=0)
        if typical >= 3:
            for i, band in enumerate(bands):
                if len(band)+1 >= typical or bounds[i+1]-bounds[i] > 1.08*np.median(np.diff(bounds)):
                    continue
                signal = fg[bounds[i]:bounds[i+1], left:right].mean(0)
                pitch = width/typical
                distances = np.diff([left]+[x for x, _ in band]+[right])
                if max(distances) < 1.58*pitch:
                    continue
                for k in range(1, typical):
                    if any(abs(x-left-k*pitch) < .48*pitch for x, _ in band):
                        continue
                    lo, hi = round((k-.23)*pitch), round((k+.23)*pitch)
                    index = lo+int(signal[lo:hi].argmin())
                    if signal[index] >= .96:
                        index = round(k*pitch)
                    if not all(abs(x-left-index) > .55*pitch for x, _ in band):
                        index = round(k*pitch)
                    if all(abs(x-left-index) > .48*pitch for x, _ in band):
                        band.append((left+index, 0.))
                band.sort()
    count = len(bands)+sum(map(len, bands))
    if not 2 <= count <= limit:
        return None
    # Trace corridors at preview resolution before following fine outlines
    # on the source. Avoid jumping to adjacent valleys.
    fine = np.asarray(rgb.resize((2*w, 2*h), Image.Resampling.LANCZOS))
    cost = np.where(fine.min(axis=2) > 232, 0., np.where(fine.max(axis=2) < 100, .12, 1.))
    # Crossing an object interior is expensive even on very dark hair.
    # Compare colors across each possible boundary along its normal.
    def edges_across(pixels, base):
        sample = np.pad(pixels.astype(float), ((3,3),(0,0),(0,0)), mode="edge")
        change = np.maximum.reduce([np.abs(sample[3+k:3+k+len(base)]-sample[3-k:3-k+len(base)]).max(2)
                                    for k in (1, 2, 3)])
        return np.where(base == 0, 0, .02 + np.minimum(1., base+.44)*np.exp(-change/49))

    def corridor(field, center, span):
        path = _seam(field, [[0, center]], 2, radius=max(3, round(.85*span)))
        return [[j/2, int(path[j])/2] for j in range(0, len(path), 2)]

    def separators(field, edges):
        return [corridor(field, b, min(b-a, c-b))
                for a, b, c in zip(edges, edges[1:], edges[2:])]

    # A narrow neck creates a misleading valley just above a buried row.
    # Prefer the lower outline when most pixels on that line are still ink.
    heights = np.diff(bounds)
    for i in range(1, len(bounds)-1):
        y = bounds[i]
        if heights[i-1] < .18*height and fg[y-3:y+4, left:right].mean() > .54:
            bounds[i] += round(.31*min(heights[i-1:i+1]))
        elif heights[i-1] > 1.08*np.median(heights) and fg[y-3:y+4, left:right].mean() > .48:
            bounds[i] -= round(.13*heights[i-1])
    vertical = edges_across(fine.transpose(1,0,2), cost.T)
    return dict(width=w, rows=separators(edges_across(fine, cost), bounds),
                cuts=[separators(vertical, [left]+[x for x, _ in band]+[right])
                      for band in bands])
