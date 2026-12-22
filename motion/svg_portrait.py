"""Semantic layer discovery and crop-aware staging for authored SVGs."""
import re
from xml.etree import ElementTree as ET

from .io import local, raster


def layer_groups(root):
    """Unwrap containers, never promote paint definitions or split multi-object tiles."""
    def walk(parent, parents):
        for child in parent:
            if local(child.tag) != 'g':
                continue
            name = (child.get("id") or "").strip()
            tile = re.match(r"^(?:t\d+-)?obj-", name)
            # Named pieces with their own shapes stay together. Wrappers often
            # carry a clip or transform which must remain in the original tree.
            elements = {local(e.tag) for e in child} - {"title", "desc", "defs", "style"}
            if not tile and (not name or elements == {"g"}) and len(parents) < 24:
                nested = list(walk(child, parents + (child,)))
                if nested:
                    yield from nested
                    continue
            if name:
                yield child, parents
    return walk(root, ())


def measure(root, child, parents, vb):
    doc = ET.Element(root.tag, root.attrib)
    group = doc
    for node in (root, *parents):
        if node is not root:
            group = ET.SubElement(group, node.tag, node.attrib)
        group.extend(el for el in node if local(el.tag) in ("defs", "style"))
    group.append(child)
    x, y, w, h = vb
    scale = 512 / max(w, h)
    width, height = max(1, round(w*scale)), max(1, round(h*scale))
    rect = raster(ET.tostring(doc), width, height).getchannel("A").getbbox()
    if rect:
        return [round((x+w*a/width if i % 2 == 0 else y+h*a/height), 2)
                for i, a in enumerate(rect)]


def framing(svg, summary):
    """Require a broad cropped lower edge, a face and no legs. Never infer missing feet."""
    box = summary['viewBox']
    slots = summary['part_rig']['slots']
    if slots['legs_ground'] or not slots['head_part']:
        return None
    faces = [x['bbox'] for x in summary['layers']
             if re.search(r'(^|[-_])(face|head)($|[-_])', x['id'], re.I)]
    if not faces or max(b[3]-b[1] for b in faces) < .29*box[3]:
        return None
    alpha = raster(svg, max(1, min(1280, round(320*box[2]/box[3]))), 320).getchannel('A')
    bounds = alpha.point(lambda v: 255 if v > 96 else 0).getbbox()
    if not bounds:
        return None
    l, t, r, b = bounds
    edge = alpha.crop((l, b-1, r, b))
    if sum(edge.histogram()[97:]) < .48*(r-l):
        return None
    return dict(kind="bust" if slots["torso"] else "head", top=t/320, bottom=b/320,
                center=(l+r)/(2*alpha.width))


def stage_portrait(plan, profile):
    plan["framing"] = profile
    plan["ground_shadow"]["enabled"] = False
    # Keep the crop outside the shot even during the most extreme keyframe.
    for key, limit in (("translate_x", .025), ("translate_y", .075), ("rotate_deg", 2)):
        plan['actor'][key] = [[at, max(-limit, min(limit, v))] for at, v in plan['actor'][key]]
    for key in ("pan_x", "pan_y", "tilt_deg"):
        plan["camera"][key] = [[0, 0], [1, 0]]
    plan["camera"]["zoom"] = [[t, max(1, min(1.02, v))] for t, v in plan["camera"]["zoom"]]


def wants_jump(prompt):
    return (bool(re.search(r"起跳|跳起|跃起|蹦起|小跳|向上跳|跳一下|跳跃|\b(?:jump|hop|leap)\b", prompt, re.I))
            and not re.search(r"(?:不要|禁止|不许|不|别|避免|no |without |don't )\s*(?:再|做|轻快)?(?:跳|起跳|跃|蹦|jump|hop|leap)", prompt, re.I))


def _arc(t, peak, half, amplitude):
    """Ballistic flight, with matched velocities at push-off and first contact."""
    start, end = peak-half, peak+half
    speed = 2*amplitude/half
    def ease(u):
        u = min(1, max(0, u))
        return u*u*(3-2*u)
    if start <= t <= end:
        return amplitude*(((t-peak)/half)**2-1)
    if t < start:
        u = (start-t)/half
        if u > .56:
            return amplitude*.35*ease((2.1-u)/1.54)
        v = u/.56
        return amplitude*.35*ease(v) + speed*half*u*(1-v)**2
    u = (t-end)/half
    if u < .5:
        v = u/.5
        return amplitude*.29*ease(v) + speed*half*u*(1-v)**2
    if u < 1.55:
        return amplitude*(.29-.355*ease((u-.5)/1.05))
    return -.065*amplitude*(1-ease((u-1.55)/1.2))


def _spring(values, dt, omega, drag):
    # Integrate a damped, driven oscillator with substeps at the model frame rate.
    out, pos, speed = [], values[0], 0.
    for a, b in zip([pos] + values[:-1], values):
        for sub in range(1, 9):
            target = a + (b-a)*sub/8
            speed += (omega**2 * (target-pos) - 2*omega*drag*speed)*dt/8
            pos += speed*dt/8
        out.append(pos)
    return out


def choreograph(plan, summary, prompt, duration, fps=30):
    """Constrain the director's keys against the measured anatomy; retain the raw plan separately."""
    from .svg_motion_ai import _eval_track
    rig = summary['part_rig']
    slots = rig['slots']
    jump = wants_jump(prompt)
    hair = bool(re.search(r"发梢|头发|发丝|长发|辫子|hair|braid", prompt, re.I))
    if not jump and not hair:
        return
    boxes = [x['bbox'] for x in summary['layers'] if re.search(r'(^|[-_])(face|head)($|[-_])', x['id'], re.I)]
    if not boxes:
        raise ValueError("需要独立脸部图层，请使用分层 SVG。")
    groups = {k: 'back' for k in slots["hair_back"]}
    groups.update({k: 'front' for k in slots['head_part'] if re.search("hair|bang", k, re.I)})
    if hair and not groups:
        raise ValueError("没有独立的头发轮廓，无法制作发梢随动。请导入分层 SVG。")
    groups.update({k: 'neck' for k in slots["torso"] if 'neck' in k.lower()})
    count = round(fps*duration)
    dt = duration/(count-1)
    times = [i*dt for i in range(count)]
    height = summary['viewBox'][3]
    actor = plan["actor"]
    parts = plan['part_motions']
    raw = actor["translate_y"]
    peak_time, depth = min(raw, key=lambda kv: kv[1])
    if depth > -.008:
        peak_time, depth = max(raw, key=lambda kv: abs(kv[1]))
    amp = min(.116, max(.087, abs(depth)))
    half = min(.266, duration*.135)
    peak = min(duration-half*3.9, max(3.25*half, (peak_time or .42)*duration))
    move = [_arc(t, peak, half, amp) if jump else _eval_track(raw, t/duration) for t in times]
    def series(name, channel):
        keys = parts.get(name, {}).get(channel) or [[0, 0], [1, 0]]
        return [_eval_track(keys, t/duration) for t in times]
    turn = series('head', 'rotate_deg')
    wind = series('hair_back', 'rotate_deg')
    def track(seq):
        return [[round(i/(count-1), 7), round(value, 6)] for i, value in enumerate(seq)]
    upper = _spring(move, dt, 29., .68)
    # Shoulders absorb the impulse first. Keep skull scale and facial landmarks rigid.
    head = [max(-3.2, min(3.2, a*.48 + (b-y)*38)) for a,b,y in zip(turn,upper,move)]
    nod = [max(-.014,min(.014,(b-y)*.33))*height for b,y in zip(upper,move)]
    if jump:
        actor.update(translate_y=track(move), translate_x=track([0.]*count), rotate_deg=track([0.]*count),
                     sway_deg=0., breathe_amp=0., scale_x=[[0,1],[1,1]], scale_y=[[0,1],[1,1]])
        plan["camera"]["zoom"] = [[0.,1.],[1.,1.]]
        parts["upper_body"] = {"rotate_deg":track([-.24*a for a in head]),"translate_y":track([0.]*count)}
    parts["head"] = dict(rotate_deg=track(head), translate_y=track(nod))
    # A rooted strand bends along its length. Do not also spin the whole hair group.
    parts.pop("hair_back", None)
    if jump and "眨眼" not in prompt and "blink" not in prompt.lower():
        parts.pop("eyes_blink", None)
    rows = [dict(head=h, nod=n) for h,n in zip(head,nod)]
    for layer, omega, damping in (("front", 17., .48), ("back", 12.8, .43)):
        response = _spring(upper, dt, omega, damping)
        follow = _spring(head, dt, omega*.8, damping)
        for i, row in enumerate(rows):
            lag = response[i]-upper[i]
            spread = min(.062, max(-.014, -.72*lag + .20*abs(lag)))
            swing = .006*(head[i]-follow[i]) + .002*wind[i] + .14*lag
            row[layer] = [round(height*x, 4) for x in (spread, swing, min(.028,max(-.035,.47*lag)))]
    plan.update(schema="unlimited-motion.svg-motion.v3", layer_motions=[],part_rig=rig,
                dynamics=dict(groups=groups, face=max(boxes,key=lambda b:b[3]-b[1]),frames=rows,
                              jump=jump, hair=hair, apex=peak, flight_seconds=2*half,
                              correction="constrained-flight" if jump else "strand-follow"))
    validate_dynamics(plan)


def validate_dynamics(plan):
    dyn = plan['dynamics']
    ys = [v for _,v in plan["actor"]["translate_y"]]
    if dyn['jump']:
        i = ys.index(min(ys))
        if not (0 < i < len(ys)-1 and min(ys) < -.04 and max(ys[:i]) > .006
                and max(ys[i+1:]) > .006 and abs(ys[-1]-ys[0]) < .003):
            raise ValueError("起跳未通过蓄力、腾起和回稳检查")
    if dyn["hair"]:
        activity = max(abs(a-b) for key in ('front', 'back') if key in dyn["groups"].values()
                       for frame in dyn['frames'] for a,b in zip(frame[key], dyn["frames"][0][key]))
        if activity < 1:
            raise ValueError("缺少独立发梢随动，请调整动作描述")


class FlightSound:
    """Feed the same lift track to the existing takeoff/landing Foley detector."""
    def __init__(self, plan, duration):
        self.spec = {}
        self.track = plan["actor"]["translate_y"]
        self.duration = duration

    def at(self, t):
        from .svg_motion_ai import _eval_track
        return {"x": 540, "lift": -800*_eval_track(self.track, t / self.duration)}


def inspect_flight(frames, width, height, transparent):
    """Measure visible motion in the rendered frames, independently of requested keys."""
    import numpy as np
    tops = []
    for buf in frames:
        image = np.frombuffer(buf, np.uint8).reshape(height, width, 4)
        band = image[:height//2, width//4:3*width//4:3]
        if transparent:
            foreground = band[:, :, 3] > 110
        else:
            foreground = np.max(np.abs(band[:, :, :3].astype(np.int16) - band[0, :, :3]), axis=2) > 55
        where = np.flatnonzero(foreground.sum(1) >= 4)
        if where.size == 0:
            return dict(status="unmeasured", reason="主体轮廓与背景对比度不足")
        tops.append(int(where[0]))
    rise, peak = tops[0]-min(tops), tops.index(min(tops))
    if rise < height*.026 or peak in (0, len(tops)-1) or min(tops) <= 1:
        raise ValueError("预览质检未测到有效上升或检测到头顶裁切，已停止交付")
    return dict(status="measured", frames=len(tops), peak_frame=peak, rise_px=rise,
                preparation_px=max(tops[:peak])-tops[0], rebound_px=max(tops[peak:])-tops[0],
                return_error_px=abs(tops[-1]-tops[0]))
