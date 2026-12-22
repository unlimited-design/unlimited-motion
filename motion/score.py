import bisect
import math
from pathlib import Path

TRACKS = ("x", "camera", "zoom", "lift", "gesture")
OPTIONAL_TRACKS = ("camera_y", "camera_roll", "shake", "sparkles", "settle")


def asset_path(name, directory):
    if name.startswith("builtin:"):
        stem = name.split(":", 1)[1]
        if stem not in {"sky", "ranges", "lake", "wood", "road", "verge"}:
            raise ValueError(f"Unknown built-in plate {stem}")
        return Path(__file__).resolve().parents[1] / "assets/world" / (stem + ".svg")
    return (Path(directory) / name).resolve()


class Score:
    def __init__(self, spec):
        self.spec = spec
        self.locomotion = None
        self.locomotion_scale = 0.0
        self.locomotion_follow = float(spec.get("locomotion_follow", 0.0))
        if not 0.0 <= self.locomotion_follow <= 1.0:
            raise ValueError("locomotion_follow must be between 0 and 1")
        if spec.get("version") not in (1, 2):
            raise ValueError("Unsupported take version")
        if spec.get("walk_profile") not in (None, "heel_to_toe", "run"):
            raise ValueError("walk_profile must be heel_to_toe or run")
        keys = spec["score"]
        self.times = [k["t"] for k in keys]
        if (len(keys) < 2 or self.times[0] != 0
                or any(not math.isfinite(t) for t in self.times)
                or any(b <= a for a, b in zip(self.times, self.times[1:]))):
            raise ValueError("Score times must increase strictly from zero")
        self.duration = self.times[-1]
        if self.duration > 600 or self.duration <= 0:
            raise ValueError("Take duration must be in (0, 600] seconds")
        for k in ("width", "height", "fps"):
            if type(spec[k]) is not int or spec[k] < 1:
                raise ValueError(f"Invalid {k}")
        w, h = spec["width"], spec["height"]
        if w % 2 or h % 2 or min(w, h) < 16 or max(w, h) > 8192 or w > 4 * h or h > 4 * w:
            raise ValueError("Use an even video size within 4:1 aspect ratio (e.g. 16:9, 9:16, 3:4, 1:1)")
        if not (0 < spec["actor_height"] <= 500 and 0 <= spec["foot_anchor"] <= 1 and math.isfinite(spec["ground"])):
            raise ValueError("Invalid actor placement")
        layers = spec.get("layers", [])
        if (not layers and not spec.get("transparent_bg")) or any(not math.isfinite(l["depth"]) for l in layers):
            raise ValueError("Take needs finite depth values for its scenery")
        if spec.get("beacon") and (spec["beacon"]["rise"] <= 0 or not all(
                math.isfinite(spec["beacon"][k]) for k in ("x", "y", "time", "rise"))):
            raise ValueError("Invalid beacon event")
        if spec.get("audio", "none") not in ("score", "foley", "none"):
            raise ValueError("audio must be score, foley, or none")
        shutter = float(spec.get("shutter_angle", 0.0))
        if not (math.isfinite(shutter) and 0.0 <= shutter <= 360.0):
            raise ValueError("shutter_angle must be in [0, 360]")
        vignette = float(spec.get("vignette", 0.0))
        if not (math.isfinite(vignette) and 0.0 <= vignette <= 0.6):
            raise ValueError("vignette must be in [0, 0.6]")

        self.curves = {}
        for k in TRACKS:
            y = [p[k] for p in keys]
            if not all(map(math.isfinite, y)) or (k == "zoom" and min(y) <= 0):
                raise ValueError(f"Invalid {k} track")
            self.curves[k] = make_curve(self.times, y)
        for k in OPTIONAL_TRACKS:
            y = [float(p.get(k, 0.0)) for p in keys]
            if (not all(map(math.isfinite, y))
                    or (k in ("shake", "sparkles") and min(y) < 0)
                    or (k in ("sparkles", "settle") and not (0.0 <= min(y) <= max(y) <= 1.0))):
                raise ValueError(f"Invalid {k} track")
            self.curves[k] = make_curve(self.times, y)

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

        self.channels = {}
        for name, bkeys in spec.get("bone_tracks", {}).items():
            if not bkeys or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in bkeys):
                raise ValueError(f"Invalid bone track {name}")
            times = [p[0] for p in bkeys]
            if times[0] < 0 or times[-1] > self.duration or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError(f"Invalid key order on {name}")
            self.channels[name] = (times, make_curve(times, [p[1] for p in bkeys]))

        self.scale_channels = {}
        for name, skeys in spec.get("scale_tracks", {}).items():
            if not skeys or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in skeys):
                raise ValueError(f"Invalid scale track {name}")
            times = [p[0] for p in skeys]
            if times[0] < 0 or times[-1] > self.duration or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError(f"Invalid key order on scale track {name}")
            sxs = [p[1] for p in skeys]
            sys_ = [p[2] for p in skeys]
            if any(not (0.1 <= v <= 5.0) for v in (*sxs, *sys_)):
                raise ValueError(f"Scale values on {name} must lie in [0.1, 5.0]")
            self.scale_channels[name] = (times, make_curve(times, sxs), make_curve(times, sys_))

        self.actor_scale_track = None
        if "actor_scale" in spec:
            akeys = spec["actor_scale"]
            if not akeys or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in akeys):
                raise ValueError("Invalid actor_scale track")
            atimes = [p[0] for p in akeys]
            if atimes[0] < 0 or atimes[-1] > self.duration or any(a >= b for a, b in zip(atimes, atimes[1:])):
                raise ValueError("Invalid key order on actor_scale track")
            asxs = [p[1] for p in akeys]
            asys = [p[2] for p in akeys]
            if any(not (0.1 <= v <= 5.0) for v in (*asxs, *asys)):
                raise ValueError("Scale values on actor_scale must lie in [0.1, 5.0]")
            self.actor_scale_track = (atimes, make_curve(atimes, asxs), make_curve(atimes, asys))

        self.swap_channels = {}
        for slot, vkeys in spec.get("swap_tracks", {}).items():
            if not isinstance(slot, str) or not slot or not vkeys:
                raise ValueError(f"Invalid swap track {slot}")
            times, vals = [], []
            for entry in vkeys:
                if len(entry) != 2 or not math.isfinite(entry[0]) or not isinstance(entry[1], str) or not entry[1]:
                    raise ValueError(f"Invalid swap entry on {slot}")
                times.append(float(entry[0]))
                vals.append(entry[1])
            if times[0] < 0 or times[-1] > self.duration or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError(f"Invalid key order on swap track {slot}")
            self.swap_channels[slot] = (times, vals)

        self.flip_default = bool(spec.get("flip_x", False))
        self.flip_track = None
        if "flip_tracks" in spec:
            fkeys = spec["flip_tracks"]
            if not fkeys:
                raise ValueError("flip_tracks cannot be empty")
            ftimes, fvals = [], []
            for entry in fkeys:
                if len(entry) != 2 or not math.isfinite(entry[0]) or not isinstance(entry[1], bool):
                    raise ValueError("flip_tracks entries must be [time, bool]")
                ftimes.append(float(entry[0]))
                fvals.append(entry[1])
            if ftimes[0] < 0 or ftimes[-1] > self.duration or any(a >= b for a, b in zip(ftimes, ftimes[1:])):
                raise ValueError("Invalid key order on flip_tracks")
            self.flip_track = (ftimes, fvals)

        self.audio_tracks = []
        for idx, track in enumerate(spec.get("audio_tracks", [])):
            if not isinstance(track, dict) or not isinstance(track.get("asset"), str) or not track["asset"]:
                raise ValueError(f"Invalid audio_tracks[{idx}] asset")
            start = float(track.get("start", 0.0))
            volume = float(track.get("volume", 1.0))
            fade_in = float(track.get("fade_in", 0.0))
            fade_out = float(track.get("fade_out", 0.0))
            if not all(math.isfinite(v) and v >= 0 for v in (start, volume, fade_in, fade_out)):
                raise ValueError(f"Invalid audio_tracks[{idx}] timing or volume")
            self.audio_tracks.append({
                "asset": track["asset"],
                "start": start,
                "volume": volume,
                "fade_in": fade_in,
                "fade_out": fade_out,
            })

        self.wrist = None
        if "wrist_track" in spec:
            track = spec["wrist_track"]
            wkeys = track["keys"]
            if (track["bend"] not in (-1, 1) or not wkeys
                    or any(len(key) != 3 or not all(map(math.isfinite, key)) for key in wkeys)):
                raise ValueError("wrist_track needs a fixed bend side and [time, x, y] keys")
            times = [key[0] for key in wkeys]
            if times[0] < 0 or times[-1] > self.duration or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError("Invalid wrist_track times")
            if {"arm", "forearm"} & self.channels.keys():
                raise ValueError("wrist_track owns the arm and forearm during this take")
            self.wrist = (
                times,
                make_curve(times, [k[1] for k in wkeys]),
                make_curve(times, [k[2] for k in wkeys]),
                track["bend"],
            )

    def wrist_at(self, t):
        if self.wrist is None:
            return None
        times, x, y, bend = self.wrist
        return (sample(times, x, t), sample(times, y, t)), bend

    def angles(self, t):
        return {k: sample(times, curve, t) for k, (times, curve) in self.channels.items()}

    def scales_at(self, t):
        return {k: (sample(times, cx, t), sample(times, cy, t))
                for k, (times, cx, cy) in self.scale_channels.items()}

    def actor_scale_at(self, t):
        if self.actor_scale_track is None:
            return (1.0, 1.0)
        times, cx, cy = self.actor_scale_track
        return (sample(times, cx, t), sample(times, cy, t))

    def swaps_at(self, t):
        out = {}
        for slot, (times, vals) in self.swap_channels.items():
            idx = bisect.bisect_right(times, t) - 1
            out[slot] = vals[max(0, idx)]
        return out

    def flip_at(self, t):
        if self.flip_track is None:
            return self.flip_default
        times, vals = self.flip_track
        idx = bisect.bisect_right(times, t) - 1
        return vals[0] if idx < 0 else vals[idx]

    def at(self, t):
        channels = {k: sample(self.times, curve, t) for k, curve in self.curves.items()}
        if self.locomotion is not None:
            travel = self.locomotion_scale * self.locomotion.distance(t)
            channels["x"] = self.curves["x"][0][0] + travel
            channels["camera"] += self.locomotion_follow * travel
        return channels


def make_curve(times, y):
    delta = [(b - a) / (v - u) for a, b, u, v in zip(y, y[1:], times, times[1:])]
    slopes = [0.]
    for a, b in zip(delta, delta[1:]):
        slopes.append(2 * a * b / (a + b) if a * b > 0 else 0.)
    return y, slopes + [0.]


def sample(times, curve, t):
    y, m = curve
    if t <= times[0]:
        return y[0]
    if t >= times[-1]:
        return y[-1]
    i = bisect.bisect_right(times, t) - 1
    dt = times[i + 1] - times[i]
    u = (t - times[i]) / dt
    u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * y[i] + (u3 - 2 * u2 + u) * dt * m[i]
            + (-2 * u3 + 3 * u2) * y[i + 1] + (u3 - u2) * dt * m[i + 1])
