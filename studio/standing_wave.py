"""Bind a freely hanging arm from a front-view transparent Studio cutout."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image


def wave_request(topic):
    if (not re.search(r"挥手|招手|摆手|[左右]手.{0,4}挥", topic)
            or not re.search(r"原地|站定|脚别挪|脚不动|站在|站着", topic)
            or re.search(r"边走|走向|走到|跑|背对|背面|侧面|双手|两只手|不挥|别挥|不要挥|不许挥|不招手", topic)):
        return None
    times = re.search(r"(?:挥|招|摆)(?:手)?(?:了)?([一二两三四五\d]+)(?:次|下|遍)", topic)
    word = times[1] if times else "两"
    count = int(word) if word.isdigit() else {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}.get(word)
    if count and 1 <= count <= 5:
        return dict(count=count, left="左手" in topic)
    return None


def bind_wave(path: Path, request: dict) -> dict | None:
    """Require actual gaps between sleeve and torso, not a guessed rectangle."""
    with Image.open(path) as im:
        if "A" not in im.getbands():
            return None
        alpha = np.asarray(im.getchannel("A")) > 96
    if request["left"]:
        alpha = alpha[:, ::-1]
    h, w = alpha.shape
    if h < 180 or not 0.24 <= w / h <= 0.58:
        return None
    # In this normalized view the active arm is on the left. Measure the outer
    # silhouette and first transparent run ending at a substantial torso span.
    gaps = []
    for y in range(round(h * .31), round(h * .61)):
        xs = np.flatnonzero(alpha[y])
        cuts = np.flatnonzero(np.diff(xs) > 1)
        if not len(cuts):
            continue
        i = cuts[0]
        if (.026*h < xs[i]-xs[0] < .105*h and xs[i+1] < .42*w
                and xs[i+1]-xs[i] < .09*h and xs[-1]-xs[i+1] > .30*w):
            gaps.append([int(y), int(xs[0]), int(xs[i]), int(xs[i+1])])
    if len(gaps) < .075*h or gaps[0][0] > .45*h or gaps[-1][0] < .51*h:
        return None
    rows = np.array(gaps)
    outer, inner, torso = np.median(rows[rows[:, 0] < .48*h, 1:], axis=0)
    radius = (inner - outer) * .5
    sx = torso + .10 * radius
    sy = h * .245
    ex = (inner + outer) * .5 + .18*radius
    ey = h * .365
    if not (radius > 0 and alpha[round(sy), round(sx)] and alpha[round(ey), round(ex)]):
        return None
    # Follow the torso edge even when a thumb briefly touches the hip.
    edge = []
    for y, _, a, b in gaps[::max(1, h//110)]:
        if y >= .49*h:
            break
        edge.append([round((a+b)/2), y])
    if not edge:
        return None
    end = min(round(.63*h), gaps[-1][0] + round(.018*h))
    # Below the cuff, a gap between fingers can resemble the gap to the leg.
    # Interpolate the hip contour from either side of the hand instead.
    lower = np.flatnonzero(alpha[end])
    if not len(lower) or abs(lower[0]-torso) > .075*h:
        return None
    edge += [[round(torso - .10*radius), round(.51*h)],
             [round(torso - .10*radius), round(.555*h)], [int(lower[0]), end]]
    return dict(kind="standing_wave", w=w, h=h, sx=float(sx), sy=sy, ex=float(ex), ey=ey,
                radius=float(radius), edge=edge, **request)
