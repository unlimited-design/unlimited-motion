"""Front seated animals. Project the reference coat onto a joint-controlled mesh."""
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator


def seated_profile(directory, kind, prompt):
    """Require an upright alpha silhouette with a neck and joined lower limbs."""
    root = Path(directory)
    if kind != "animal" or not any(k in prompt.lower() for k in ("跳", "jump", "hop")):
        return None
    if not all((root / f).is_file() for f in ("reference.png", "matte.png")):
        return None
    with Image.open(root / "matte.png") as mask:
        box = mask.getbbox()
        if not box or not .46 < (box[2]-box[0])/(box[3]-box[1]) < .96:
            return None
        m = np.asarray(mask.crop(box).resize((160, 240))) > 120
    widths = m.sum(axis=1)
    neck = 82 + int(np.argmin(widths[82:130]))
    if (widths[neck] < 46 or widths[neck] > .90*max(widths[35:95])
            or np.median(widths[185:222]) < 85):
        return None
    if np.mean(np.count_nonzero(np.diff(m[185:222], axis=1), axis=1)>3) > .25:
        return None
    x = np.flatnonzero(m[neck]).mean()/160
    return dict(neck=[float(x), neck/240], surface="reference.png", mask="matte.png")


class SeatedActor:
    """Rigid cranium, flexible spine and paired folding legs with planted paws."""
    mode = "seated"
    def __init__(self, directory, rig, height, profile):
        from unlimited_motion.io import read_json
        from .score import Score
        spec = read_json(directory/"take.json")
        self.motion = Score(spec)
        self.height = spec["actor_height"]
        self.rig = rig
        self.neck = profile["neck"]
        with Image.open(directory/"matte.png") as mask, Image.open(directory/"reference.png") as ref:
            if ref.size != mask.size:
                raise ValueError("Reference and alpha must be registered")
            box = mask.getbbox()
            art = ref.crop(box).convert("RGB")
            art.putalpha(mask.crop(box))
            self.size = (round(height*art.width/art.height),height)
            self.texture = art.resize(self.size, Image.Resampling.LANCZOS)

    def controls(self, lift, angles, t):
        # Inverse bind pairs in units of subject height. Keep the eye and
        # muzzle region under a single rigid transform, far from leg weights.
        aspect = self.size[0]/self.size[1]
        nx, ny = self.neck
        rest, posed = [], []
        def pin(x, y, dx=0., dy=0.):
            rest.append((x*aspect,y))
            posed.append((x*aspect+dx,y+dy))
        def angle(k, limit):
            return math.radians(max(-limit,min(limit,angles.get(k,0.))))
        crouch = max(0., min(.055,-lift))
        flight = max(0., min(1.,lift/.14))
        # Anticipate extension and stagger forepaw contact using the
        # director's vertical velocity. Compress on both loaded stances.
        def height(dt):
            return self.motion.at(t+dt)["lift"]/self.height
        def ramp(x):
            u = min(1.,max(0.,x))
            return u*u*(3-2*u)
        fall = ramp(height(-.18)/.10)
        load = ramp(crouch/.034)
        reach = fall*(1.-flight)
        drive = ramp(height(.23)/.103) * (1.-ramp(max(0.,lift)/.11))
        hip = .121*flight + .152*drive + .092*reach
        yaw = angle("head",10)*.76
        roll = angle("body",8)*.42
        lean = math.sin(roll)*.31 - .035*load - .042*reach
        neck_drop = .057*load-.084*drive-.015*flight
        for y in (-.08,.08,.22,.34,ny+.025):
            for x in (-.03,.24,.5,.76,1.03):
                dx,dy=(x-nx)*aspect,y-ny
                pin(x,y,lean+(math.cos(yaw)-1)*dx-math.sin(yaw)*dy,
                    math.sin(yaw)*dx+(math.cos(yaw)-1)*dy+neck_drop)
        for x in (.08,.4,.71,.9):
            rear = ramp((x-.41)/.42)
            pin(x,.625,lean*.74+(x-.45)*load*.05,
                .036*load-.074*drive-.03*flight-rear*hip*.72)
        # Knees bend outward on loading. The hind hock extends as the
        # pelvis rises; the forepaws reach ahead of it before contact.
        for x,side,bone in ((.24,-1,"fore_far"),(.45,1,"fore"),(.68,1,"hind")):
            flex=math.sin(angle(bone,25))
            shin=math.sin(angle(bone+"_shin",25))
            near=bone.startswith("fore")
            if near:
                shift=-.048*flight-.067*reach + .013*side*flight
                pin(x,.774,side*(load*.034+flight*.014)+flex*.024+shift*.48,
                    .016*load-.063*flight-.064*drive)
                tip=flight*(.094 if side<0 else .052)+drive*.068
                for y in (.92,1.01):
                    pin(x,y,shift+flight*shin*.025,-crouch-tip*(1.15 if y<1 else .78))
            else:
                pin(.7,.762,.03*load+.024*flight+.022*drive,-hip*.76)
                pin(.69,.89,.015*load+.009*flight,-hip*.29-crouch*.6)
                pin(.65,1.,.013*flight,-.012*flight-.032*reach-crouch+.017*drive+.008*flex)
        tip=math.sin(angle("tail",18))
        for y in (.84,.96,1.04):
            pin(.93,y,.047*tip+.029*flight,-crouch-hip-.028*flight-.054*abs(tip))
        return np.array(rest),np.array(posed)

    def draw(self, canvas, pos, scale, travel, t, gesture, *, offsets, airborne, **kwargs):
        rest, posed = self.controls(airborne, offsets, t)
        inverse = RBFInterpolator(posed, rest-posed, smoothing=1e-6)
        h = self.size[1]
        step=14
        pad=.15*h
        lo=np.floor(pos-pad*scale).astype(int)
        hi=np.ceil(pos+(np.array(self.size)+pad)*scale).astype(int)
        xs,ys=[np.arange(a,b+step,step) for a,b in zip(lo,hi)]
        grid=np.stack(np.meshgrid(xs,ys),axis=-1)
        points=(grid.reshape(-1,2)-pos)/(scale*h)
        coords=((points+inverse(points))*h).reshape(grid.shape)
        mesh=[]
        for i,y in enumerate(ys[:-1]):
            for j,x in enumerate(xs[:-1]):
                quad=coords[i:i+2,j:j+2]
                mesh.append(((int(x),int(y),int(x+step),int(y+step)),
                             tuple(quad[[0,1,1,0],[0,0,1,1]].ravel())))
        rgba=self.texture.transform(canvas.size,Image.Transform.MESH,mesh,Image.Resampling.BICUBIC)
        canvas.alpha_composite(rgba)


def bind_seated(directory, spec, kind, prompt):
    if not any(frame.get("lift", 0) > 0 for frame in spec["score"]):
        return False
    profile = seated_profile(directory, kind, prompt)
    if profile is None:
        return False
    spec.update(seated_profile=profile, foot_anchor=.99)
    return True


class FrontPawsActor(SeatedActor):
    """Skin the SVG on one continuous surface using the classic joint transforms."""
    mode = "front-paw-mesh"

    def __init__(self, directory, rig, height, profile):
        from unlimited_motion.io import raster, svg_tree, viewbox
        self.rig = rig
        self.profile = profile
        svg = (directory / "actor.svg").read_bytes()
        _, _, w, h = viewbox(svg_tree(svg))
        image = raster(svg, round(height*w/h), height)
        self.texture = image.crop(image.getbbox())
        self.size = self.texture.size

    def controls(self, lift, angles, t):
        from .rig import mapped, poses
        w, h = self.size
        x0, y0, x1, y1 = self.profile["box"]
        size = np.array([w/(x1-x0), h/(y1-y0)])
        origin = np.array([x0, y0])*size
        mats, pins = poses(self.rig, size, 0, t, 0, offsets=angles)
        rest, posed = [], []
        side = self.profile["rear_side"]
        load = min(1., max(0., -lift/.08))
        air = min(1., max(0., lift/.145))
        lean = -side*(.027*load+.013*air)

        def pin(x, y, dx=0., dy=0.):
            rest.append((x*w/h, y))
            posed.append((x*w/h+dx, y+dy))

        def joint_delta(name):
            pt = pins[name][1]
            return (mapped(mats[name], pt)-pt)/h

        # A rigid skull and a flexible neck prevent the face squashing on contact.
        for y in (-.04, .12, .25, .32):
            for x in (-.03, .23, .46, .7, .96):
                p = origin+np.array([x*w, y*h])
                dx, dy = (mapped(mats["head"], p)-p)/h
                pin(x, y, dx+lean, dy+.009*load)
        for x in (.05, .32, .61, .93):
            pin(x, .49, .78*lean, -.011*load-.018*air)

        # The knees follow the FK chain. Keep both soles pinned while the
        # spine descends, then curl the distal links asymmetrically in flight.
        for n, (x, leg) in enumerate(zip(self.profile["front_paws"], ("fore_far", "fore"))):
            kx, ky = joint_delta(leg)
            tx, ty = joint_delta(leg+"_shin")
            pin(x, .69, .38*kx+(.022 if n else -.026)*load, -.024*load+.5*ky-.016*air)
            pin(x, .79, .45*kx+(.021 if n else -.026)*load, -.044*load+.7*ky-.027*air)
            for y in (.92, 1.005):
                pin(x, y, tx, min(0., lift)+ty-air*(.033 if n else .049))

        # Pelvis and folded rear legs support the seated pose, extend on
        # takeoff and tuck again above the ground. Maintain one connected coat.
        hx, hy = joint_delta("hind")
        tx, ty = joint_delta("tail")
        for x in (.65, .8, .97):
            u = x if side > 0 else 1-x
            pin(u, .655, .5*hx+tx*.3, .042-.041*load-.082*air+.6*hy)
            pin(u, .815, hx*.55+tx*.3, .098-.07*load-.127*air+.3*ty)
            pin(u, .91, tx*.4, .106-.078*load-.15*air+.25*ty)
        return np.array(rest), np.array(posed)
