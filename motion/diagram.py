"""Local layout hints for flat diagrams. No pixels or file paths go to the planner."""
from __future__ import annotations

import re
from collections import Counter, deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

def _components(mask: np.ndarray, minimum: int):
    """Extract connected fills without an OpenCV dependency on the Studio host."""
    height, width = mask.shape
    for row, col in zip(*np.nonzero(mask)):
        if not mask[row, col]:
            continue
        y0 = y1 = int(row)
        x0 = x1 = int(col)
        queue = deque([(x0, y0)])
        mask[row, col] = False
        count = 0
        while queue:
            x, y = queue.popleft()
            x0, x1 = min(x0, x), max(x1, x)
            y0, y1 = min(y0, y), max(y1, y)
            count += 1
            for i, j in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if 0 <= i < width and 0 <= j < height and mask[j, i]:
                    mask[j, i] = False
                    queue.append((i, j))
        if count >= minimum:
            yield count, (x0, y0, x1+1, y1+1)


def diagram_layout(path: Path) -> dict | None:
    """Dominant solid fills in original, uncropped image coordinates, normalized to 1000."""
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src)
        image.thumbnail((480, 320), Image.Resampling.NEAREST)
        rgba = np.asarray(image.convert("RGBA"))
    h, w = rgba.shape[:2]
    if min(w, h) < 32 or np.mean(rgba[:, :, 3] < 245) > .04:
        return None
    rgb = rgba[:, :, :3].astype(np.uint32)
    pixels = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
    colors = Counter(pixels.ravel().tolist()).most_common(16)
    flat = sum(count for _, count in colors) / (w*h)
    if flat < .85 or colors[0][1] < .25*w*h:
        return None
    regions = []
    for color, count in colors[1:]:
        if count < .0004*w*h:
            continue
        for area, (x0, y0, x1, y1) in _components(pixels == color, max(10, round(.0004*w*h))):
            if x1-x0 > .95*w and y1-y0 > .95*h:
                continue
            box = [round(v*1000) for v in (x0/w, y0/h, x1/w, y1/h)]
            regions.append((area, {"fill": f"#{color:06x}", "box": box}))
    if len(regions) < 2:
        return None
    regions.sort(key=lambda item: -item[0])
    return {"background": f"#{colors[0][0]:06x}", "aspect": round(w/h, 4),
            "flat_fraction": round(flat, 4), "regions": [r for _, r in regions[:24]]}


def validate_tracks(shot: dict) -> None:
    tracks = shot.get("tracks")
    if not isinstance(tracks, dict) or not 1 <= len(tracks) <= 24 or any(
        not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,39}", key)
        or role not in ("move", "fixed", "turn", "present") for key, role in tracks.items()
    ):
        raise ValueError(f"{shot['id']} 缺少有效的物体轨迹说明 tracks")
    pairs = shot.get("contacts", [])
    if not isinstance(pairs, list) or len(pairs) > 24 or any(
        not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
        or any(not isinstance(key, str) or key not in tracks for key in pair) for pair in pairs
    ):
        raise ValueError(f"{shot['id']} 接触对象必须是本镜已登记的两个不同物体")
