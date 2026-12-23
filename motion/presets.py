"""Deterministic version-1 takes for the Unlimited Motion skeleton and score."""
import numpy as np

from . import classic
from unlimited_motion.io import raster
from .rig import check_rig, preset

REVISION = "1928efdd677dadae49d974e957496e3112d3220d"
PRESETS = {
    "animal": {"hop": "小跳后落地", "tilt": "好奇歪头", "nod": "轻轻点头"},
    "human": {"wave": "挥手问好", "tilt": "好奇歪头", "hop": "小跳后落地"},
    "object": {"sway": "轻轻摇摆", "float": "悬浮后停稳", "hop": "小跳后落地"},
}


def _front_animal(svg, rig, report):
    """A compact, upright silhouette with paired front paws needs front-facing pivots."""
    w, h = report["sample_size_px"]
    x0, y0, x1, y1 = report["visible_bounds_px"]
    width, height = x1-x0, y1-y0
    if width / height >= .92:
        return
    mask = np.asarray(raster(svg, w, h).getchannel("A"))[y0:y1, x0:x1] > 120
    face = np.flatnonzero(mask[int(.21*height)])
    if not len(face):
        return
    for frac in (.955, .925, .9):
        row = mask[int(height*frac)]
        paws = [g for g in classic.runs(np.flatnonzero(row)) if len(g) >= .055*width]
        if len(paws) == 2:
            break
    else:
        return
    left, right = [float(np.mean(g))/width for g in paws]
    neck = float(np.mean(face))/width

    def pin(x, y):
        return [round((x0+x*width)/w, 6), round((y0+y*height)/h, 6)]

    def bone(name, a, b):
        rig["bones"][name].update(start=pin(*a), end=pin(*b))

    bone("body", (.5, .67), (neck, .33))
    bone("head", (neck, .33), (neck, .12))
    bone("charm", (neck, .39), (neck, .50))
    side = 1 if left+right < 1 else -1
    bone("tail", (.5+side*.18, .69), (.5+side*.35, .79))
    for name, x, s in (("fore_far", left, -1), ("fore", right, 1)):
        knee = (x+s*.025, .78)
        bone(name, (x, .50), knee)
        bone(name+"_shin", knee, (x, .998))
    for name, x in (("hind_far", .5+side*.09), ("hind", .5+side*.21)):
        knee = (x+side*.065, .71)
        bone(name, (x, .56), knee)
        bone(name+"_shin", knee, (x, .85))
    report["initial_fit"] = {key: report.pop(key) for key in ("matched_feet", "foot_candidates", "notes")}
    report.update(profile="front-paws", front_paws=[left, right], matched_feet=2,
                  foot_candidates=[pin(x, .998)[0] for x in (left, right)], notes=[],
                  box=[x0/w, y0/h, x1/w, y1/h], rear_side=side)


def bind(svg, kind):
    rig = preset(kind)
    report = classic.fit(svg, rig)
    if kind == "animal" and report["method"] == "silhouette-fit":
        _front_animal(svg, rig, report)
    # Disable the gait oscillator for stationary takes. Explicit joint offsets
    # still pass through the original FK/IK solver, including the two-link legs.
    rig.update(solver="classic", amplitude=0)
    check_rig(rig)
    return rig, report


def choreography(kind, action, duration, actor_height, *, seated=False):
    """Score times are seconds, joint offsets are degrees, lift is in stage units."""
    if action not in PRESETS.get(kind, {}):
        raise ValueError("未知或不适用于该主体的基础动作")
    tracks = {}
    scales = []
    lift = [(0, 0), (duration, 0)]

    def joint(name, keys):
        tracks[name] = [[round(t*duration, 6), v] for t, v in keys]

    if action == "hop":
        # Hold flight time nearly constant on longer takes. Sample the
        # ballistic arc densely so contact stays crisp under cubic interpolation.
        length = min(duration, 2.4)
        center = duration*.49
        flight = min(.466667, length*.30)
        start, stop = center-flight/2, center+flight/2
        load, impact = start-length*.085, stop+length*.048
        peak = actor_height*.148*(flight/.466667)**.65
        lift = [(0, 0), (load, 0)]
        for n in range(15):
            u = n/14
            lift.append((start+flight*u, 4*peak*u*(1-u)))
        lift.extend([(impact, 0), (duration, 0)])
        scales = [[round(t, 6), x, y] for t, x, y in [
            (0, 1, 1), (load-length*.145, 1, 1), (load, 1.028, .924),
            (start, .99, 1.025), (center, 1.012, .98), (stop, .995, 1.014),
            (impact, 1.034, .91), (impact+length*.10, .998, 1.011),
            (impact+length*.19, 1, 1), (duration, 1, 1)]]
        if seated:
            # Negative lift bends the loaded legs against fixed paw contacts.
            # The upper body's artwork keeps its original aspect ratio.
            scales = []
            lift[1:2] = [(load-length*.15, 0), (load, -.074*actor_height)]
            lift[-2:-1] = [(impact, -.082*actor_height), (impact+length*.13, 0)]
        if kind != "object":
            joint("head", [(0, 0), (.15, -3), (load/duration, 3.5), (start/duration, -3),
                           (center/duration, -1), (impact/duration, 4),
                           ((impact+length*.14)/duration, -1.5), (.90, 0), (1, 0)])
            for name, sign in (("fore", 1), ("hind", -1), ("fore_far", -1), ("hind_far", 1)):
                if name.endswith("_far") and kind != "animal":
                    continue
                upper, lower = sign*9, -sign*18
                if seated:
                    upper, lower = {"fore": (-17, 42), "fore_far": (-23, 55),
                                    "hind": (18, -35), "hind_far": (14, -30)}[name]
                for part, angle in ((name, upper), (name+"_shin", lower)):
                    keys = [(0, 0), (start, 0), (center, angle), (stop, 0), (duration, 0)]
                    if seated and name.startswith("fore"):
                        delay = .035 if name == "fore" else 0
                        keys[1:4] = [(start-.07+delay, 0), (center-.025+delay, angle),
                                     (stop-flight*.18+delay, -angle*.16), (stop, 0)]
                    tracks[part] = [[round(t, 6), a] for t, a in keys]
            if kind == "animal":
                joint("tail", [(0, 0), (load/duration, -3), (center/duration, 8),
                               (impact/duration, -5), (.87, 0), (1, 0)])
            else:
                for name, sign in (("arm", -1), ("arm_far", 1)):
                    joint(name, [(0, 0), (load/duration, 4*sign), (center/duration, 24*sign),
                                 (impact/duration, -6*sign), (.88, 0), (1, 0)])
    elif action == "tilt":
        joint("head", [(0, 0), (.13, 0), (.36, -9), (.45, -7.5), (.64, -7.5), (.88, 0), (1, 0)])
    elif action == "nod":
        joint("head", [(0, 0), (.18, -2), (.4, 8), (.58, -1), (.78, 3), (1, 0)])
        scales = [[t*duration, 1, y] for t, y in [(0, 1), (.18, 1), (.4, .973), (.58, 1), (1, 1)]]
    elif action == "wave":
        joint("arm", [(0, 0), (.25, -54), (.71, -54), (.94, 0), (1, 0)])
        joint("forearm", [(0, 0), (.27, -50), (.4, -75), (.51, -45), (.65, -70), (.94, 0), (1, 0)])
    elif action == "sway":
        joint("body", [(0, 0), (.22, -7), (.5, 6), (.76, -3), (.95, 0), (1, 0)])
    elif action == "float":
        lift = [(u*duration, v*actor_height) for u, v in [(0, 0), (.3, .11), (.5, .08), (.7, .11), (.94, 0), (1, 0)]]
    score = [dict(t=round(t, 6), x=480, camera=0, zoom=1, lift=round(y, 6), gesture=0) for t,y in lift]
    return dict(score=score, bone_tracks=tracks, **({"actor_scale": scales} if scales else {}))
