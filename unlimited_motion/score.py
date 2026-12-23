import bisect
import math
from pathlib import Path
from .io import ROOT

TRACKS=("x","camera","zoom","lift","gesture")


def asset_path(name, directory):
    if name.startswith("builtin:"):
        stem=name.split(":",1)[1]
        if stem not in {"sky","ranges","lake","wood","road","meridian","verge"}:
            raise ValueError(f"Unknown built-in plate {stem}")
        return ROOT/"assets/world"/(stem+".svg")
    return (Path(directory)/name).resolve()


class Score:
    def __init__(self, spec):
        self.spec=spec
        if spec.get("version")!=1:
            raise ValueError("Unsupported take version")
        keys=spec["score"]
        self.times=[k["t"] for k in keys]
        if len(keys)<2 or self.times[0]!=0 or any(not math.isfinite(t) for t in self.times) or any(b<=a for a,b in zip(self.times,self.times[1:])):
            raise ValueError("Score times must increase strictly from zero")
        self.duration=self.times[-1]
        if self.duration>600 or self.duration<=0:
            raise ValueError("Take duration must be in (0, 600] seconds")
        for k in ("width","height","fps"):
            if type(spec[k])!=int or spec[k]<1:
                raise ValueError(f"Invalid {k}")
        w, h = spec["width"], spec["height"]
        if w % 2 or h % 2 or (w * 9 != h * 16 and w * 4 != h * 3 and w * 16 != h * 9 and w != h):
            raise ValueError("Use an even 16:9, 3:4, 9:16 or 1:1 video size")
        if not (0<spec["actor_height"]<=500 and 0<=spec["foot_anchor"]<=1 and math.isfinite(spec["ground"])):
            raise ValueError("Invalid actor placement")
        if not spec["layers"] or any(not math.isfinite(l["depth"]) for l in spec["layers"]):
            raise ValueError("Take needs finite depth values for its scenery")
        if spec.get("beacon") and (spec["beacon"]["rise"]<=0 or not all(math.isfinite(spec["beacon"][k]) for k in ("x","y","time","rise"))):
            raise ValueError("Invalid beacon event")
        if spec.get("audio","none") not in ("score","none"):
            raise ValueError("audio must be score or none")
        if spec.get("background","skill") not in ("skill","mountain","studio","dark","transparent"):
            raise ValueError("Unknown take background")
        if spec.get("background")=="transparent" and spec.get("audio","none")!="none":
            raise ValueError("Transparent WebM requires audio=none")
        self.curves={}
        for k in TRACKS:
            y=[p[k] for p in keys]
            if not all(map(math.isfinite,y)) or (k=="zoom" and min(y)<=0):
                raise ValueError(f"Invalid {k} track")
            self.curves[k]=make_curve(self.times,y)
        self.clearances = []
        for rule in spec.get("clearances", []):
            bones, radii = rule["bones"], rule["radii"]
            gap = rule.get("gap", 0)
            start, stop = rule.get("during", [0, self.duration])
            if (len(bones) != 2 or not all(isinstance(b, str) for b in bones)
                    or bones[0] == bones[1] or len(radii) != 2
                    or not all(math.isfinite(n) and n >= 0 for n in (*radii, gap))
                    or not 0 <= start <= stop <= self.duration):
                raise ValueError("Invalid silhouette clearance rule")
            self.clearances.append((tuple(bones), tuple(radii), gap, start, stop))
        self.channels={}
        for name, keys in spec.get("bone_tracks",{}).items():
            if not keys or any(len(p)!=2 or not all(map(math.isfinite,p)) for p in keys):
                raise ValueError(f"Invalid bone track {name}")
            times=[p[0] for p in keys]
            if times[0]<0 or times[-1]>self.duration or any(a>=b for a,b in zip(times,times[1:])):
                raise ValueError(f"Invalid key order on {name}")
            self.channels[name]=(times,make_curve(times,[p[1] for p in keys]))

        self.wrist = None
        if "wrist_track" in spec:
            track = spec["wrist_track"]
            keys = track["keys"]
            if (track["bend"] not in (-1, 1) or not keys
                    or any(len(key) != 3 or not all(map(math.isfinite, key)) for key in keys)):
                raise ValueError("wrist_track needs a fixed bend side and [time, x, y] keys")
            times = [key[0] for key in keys]
            if times[0] < 0 or times[-1] > self.duration or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError("Invalid wrist_track times")
            if {"arm", "forearm"} & self.channels.keys():
                raise ValueError("wrist_track owns the arm and forearm during this take")
            self.wrist = times, make_curve(times, [k[1] for k in keys]), make_curve(times, [k[2] for k in keys]), track["bend"]

    def wrist_at(self, t):
        if self.wrist is None:
            return None
        times, x, y, bend = self.wrist
        return (sample(times, x, t), sample(times, y, t)), bend

    def angles(self,t):
        return {k:sample(times,curve,t) for k,(times,curve) in self.channels.items()}

    def at(self,t):
        return {k:sample(self.times,curve,t) for k,curve in self.curves.items()}


def make_curve(times,y):
    delta=[(b-a)/(v-u) for a,b,u,v in zip(y,y[1:],times,times[1:])]
    slopes=[0.]
    for a,b in zip(delta,delta[1:]):
        slopes.append(2*a*b/(a+b) if a*b>0 else 0.)
    return y,slopes+[0.]


def sample(times,curve,t):
    y,m=curve
    if t<=times[0]: return y[0]
    if t>=times[-1]: return y[-1]
    i=bisect.bisect_right(times,t)-1
    dt=times[i+1]-times[i]
    u=(t-times[i])/dt
    u2,u3=u*u,u*u*u
    return (2*u3-3*u2+1)*y[i]+(u3-2*u2+u)*dt*m[i]+(-2*u3+3*u2)*y[i+1]+(u3-u2)*dt*m[i+1]
