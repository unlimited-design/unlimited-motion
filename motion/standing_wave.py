"""Bind a freely hanging arm from a front-view transparent Studio cutout."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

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
    # Measure the sleeve locally. The cuff is narrower than the elbow and
    # the hanging hand is not necessarily centered on the forearm axis.
    def section(y, limit):
        span = np.flatnonzero(alpha[round(y), :round(limit)])
        if len(span) < .024*h:
            return None
        return float((span[0]+span[-1])/2), float((span[-1]-span[0]+1)/2)

    er = radius
    elbow = section(ey, edge[0][0])
    if elbow and .72*radius < elbow[1] < 1.55*radius:
        ex, er = elbow
    cuff = rows[(rows[:, 0] > .478*h) & (rows[:, 0] < .506*h)]
    wrist = {}
    if len(cuff):
        wy, _, _, torso_x = min(cuff, key=lambda row: abs(row[0] - .493*h))
        cut = section(wy, torso_x)
        if cut and .42*radius < cut[1] < 1.2*radius and end-wy > .055*h:
            wrist = dict(wx=cut[0], wy=int(wy), wr=cut[1])
    return dict(kind="standing_wave", w=w, h=h, sx=float(sx), sy=sy, ex=float(ex), ey=ey,
                radius=float(radius), er=float(er), edge=edge, **wrist, **request)
