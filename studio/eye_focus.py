"""Measure paired dark pupils and small catchlights in displayed asset coordinates."""
import base64
import io
import re
import numpy as np
from PIL import Image


def wants_eye(topic):
    return bool(re.search(r"眼睛|[左右]眼|瞳孔|眼部|\b(?:eyes?|pupil)\b", topic, re.I)
                and re.search(r"放大|特写|像素|微距|推近|zoom|close.up", topic, re.I))


def _candidates(im):
    scale = min(1., 800/max(im.size))
    w, h = (round(d*scale) for d in im.size)
    if min(w, h) < 48:
        return []
    a = np.asarray(im.resize((w, h), Image.Resampling.LANCZOS), dtype=float)
    gray = a[:, :, :3].mean(2)
    valid = a[:, :, 3] > 180
    gray[~valid] = 0
    yy, xx = np.mgrid[:h:2, :w:2]
    found = []
    for radius in np.unique(np.geomspace(4, max(5, min(w, h)/10), 14).round().astype(int)):
        def sample(factor):
            t = np.arange(16)*np.pi/8
            x = (xx[...,None]+np.cos(t)*radius*factor).round().astype(int).clip(0,w-1)
            y = (yy[...,None]+np.sin(t)*radius*factor).round().astype(int).clip(0,h-1)
            return gray[y,x]
        inside = sample(.55)
        outside = sample(1.33)
        contrast = outside - inside
        score = contrast.clip(-50,120).mean(2) - .38*inside.std(2)
        score[(contrast>22).sum(2)<10] = 0
        for _ in range(14):
            i, j = np.unravel_index(score.argmax(),score.shape)
            value = float(score[i,j])
            if value < 20:
                break
            x, y, r = int(xx[i,j]), int(yy[i,j]), int(radius)
            score[(xx-x)**2+(yy-y)**2 < (r*1.6)**2] = 0
            if not (r < x < w-r and r < y < h-r and valid[y,x]):
                continue
            crop = gray[y-r:y+r+1,x-r:x+r+1].copy()
            dy, dx = np.mgrid[-r:r+1,-r:r+1]
            # Require a contiguous dark pupil, even between radial samples.
            core = dx*dx+dy*dy <= (.72*r)**2
            if (crop[core] < 100).mean() < .8 or not valid[y-r:y+r+1,x-r:x+r+1][core].all():
                continue
            crop[(dx*dx+dy*dy) > (.9*r)**2] = 0
            u,v = np.unravel_index(crop.argmax(),crop.shape)
            if crop[u,v] < max(110, inside[i,j].mean()+65):
                continue
            gy, gx = y+u-r, x+v-r
            t = np.arange(24)*np.pi/12
            ring = gray[(gy+np.sin(t)*max(2,r*.36)).round().astype(int).clip(0,h-1),
                        (gx+np.cos(t)*max(2,r*.36)).round().astype(int).clip(0,w-1)]
            isolation = crop[u,v] - np.percentile(ring, 70)
            if isolation < 65 or inside[i,j].mean() > 100:
                continue
            value += .45*isolation
            found.append((value, (x+.5)/scale,(y+.5)/scale,r/scale))
    return sorted(found, reverse=True)


def locate(im, topic):
    im = im.convert('RGBA')
    candidates = _candidates(im)
    pairs = []
    for i, a in enumerate(candidates):
        for b in candidates[:i]:
            dx, dy = abs(a[1]-b[1]), abs(a[2]-b[2])
            ratio = min(a[3],b[3])/max(a[3],b[3])
            if ratio < .61 or dy > .55*dx or not 4 < dx/max(a[3],b[3]) < 23:
                continue
            pairs.append(((min(a[0],b[0])+.25*max(a[0],b[0]))*ratio**.5, a,b))
    if not pairs:
        return None
    _, a,b = max(pairs)
    side = 'left' if re.search('左眼|left eye',topic,re.I) else 'right'
    _,x,y,r = sorted((a,b),key=lambda c:c[1])[int(side=='left')]
    gray = np.asarray(im.convert("L"),float)
    y0,x0 = int(y-r),int(x-r)
    patch = gray[y0:int(y+r+1),x0:int(x+r+1)].copy()
    py,px = np.indices(patch.shape)
    patch[(py+y0+.5-y)**2+(px+x0+.5-x)**2 > (.93*r)**2] = 0
    iy,ix = np.unravel_index(patch.argmax(),patch.shape)
    weights = (patch-patch.max()*.62).clip(0)
    weights[(px-ix)**2+(py-iy)**2 > max(2,r*.3)**2] = 0
    if not weights.sum():
        return None
    hx = x0+.5+np.average(px,weights=weights)
    hy = y0+.5+np.average(py,weights=weights)
    return dict(side=side, x=round(x,2), y=round(y,2), radius=round(r,2),
                hx=round(float(hx),2), hy=round(float(hy),2), method='paired-pupils')


def bind_eye(subject, topic):
    with Image.open(subject["path"]) as im:
        focus = locate(im, topic)
        if not focus:
            raise ValueError("无法可靠定位双眼和瞳孔高光，已停止生成眼部特写。")
        x, y = int(focus["hx"]), int(focus["hy"])
        patch = im.convert("RGB").crop((x-9, y-9, x+10, y+10))
        subject["eye_pixels"] = ["#%02x%02x%02x" % rgb for rgb in patch.getdata()]
        small = im.convert("RGBA")
        small.thumbnail((56, 56), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        small.save(buffer, format="PNG")
        subject["low_res_data_uri"] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        subject["eye_focus"] = focus
        return focus


def pixel_cues(cues, words):
    """Separate the subject from the result at the spoken verb."""
    result = []
    for cue in cues:
        match = re.search(r"变成|变为|变得", cue["text"])
        aligned = [w for w in words if cue["start"] <= w["start"] < cue["end"]]
        if (match and match.start() >= 2 and len(aligned) > match.start()
                and "".join(w["word"] for w in aligned).startswith(cue["text"][:match.end()])):
            split = aligned[match.start()]["start"]
            if cue["start"]+.6 < split < cue["end"]-.6:
                result.append(dict(cue, text=cue["text"][:match.start()], end=split))
                cue = dict(cue, text=cue["text"][match.start():], start=split)
        result.append(cue)
    return result
