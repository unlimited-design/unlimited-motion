"""Deterministic secondary spring-damper physics for trailing bones (hair, tails, scarves, charms)."""
import math
import numpy as np

from .rig import poses

DEFAULT_SPRING = {
    "stiffness": 36.0,
    "damping": 5.0,
    "inertia": 0.85,
    "gravity": 8.0,
    "limit": 35.0,
}


def validate_springs(rig):
    springs = rig.get("springs")
    if not springs:
        return {}
    if not isinstance(springs, dict):
        raise ValueError("rig.springs must be an object mapping bone names to spring settings")
    bones = rig["bones"]
    clean = {}
    for name, raw in springs.items():
        if name not in bones or name == "body":
            raise ValueError(f"Spring bone {name!r} must be a non-root bone in rig.bones")
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid spring config for {name}")
        cfg = {**DEFAULT_SPRING, **raw}
        for key in ("stiffness", "damping", "inertia", "gravity", "limit"):
            val = float(cfg[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite spring parameter {key} on {name}")
            cfg[key] = val
        if not (0.5 <= cfg["stiffness"] <= 500.0):
            raise ValueError(f"Spring stiffness on {name} must lie in [0.5, 500]")
        if not (0.0 <= cfg["damping"] <= 200.0):
            raise ValueError(f"Spring damping on {name} must lie in [0, 200]")
        if not (0.0 <= cfg["inertia"] <= 10.0):
            raise ValueError(f"Spring inertia on {name} must lie in [0, 10]")
        if not (0.0 <= cfg["gravity"] <= 200.0):
            raise ValueError(f"Spring gravity on {name} must lie in [0, 200]")
        if not (1.0 <= cfg["limit"] <= 120.0):
            raise ValueError(f"Spring limit on {name} must lie in [1, 120]")
        clean[name] = cfg
    return clean


class SpringTrack:
    """Precomputed secondary angular offsets sampled cleanly at any timestamp t."""

    def __init__(self, dt, samples):
        self.dt = float(dt)
        self.samples = samples  # {bone_name: np.ndarray of angles in degrees}

    def at(self, t):
        if not self.samples:
            return {}
        out = {}
        for name, arr in self.samples.items():
            if len(arr) <= 1:
                out[name] = float(arr[0]) if len(arr) == 1 else 0.0
                continue
            pos = max(0.0, min(len(arr) - 1.0, t / self.dt))
            idx = int(pos)
            if idx >= len(arr) - 1:
                out[name] = float(arr[-1])
            else:
                frac = pos - idx
                out[name] = float(arr[idx] * (1.0 - frac) + arr[idx + 1] * frac)
        return out


def simulate_springs(rig, score, actor_size, actor_height, hz=120, *, pose_at=None):
    """Integrate damped harmonic springs at a fixed substep rate across the full take.

    Running a single deterministic forward pass during Stage initialization guarantees
    identical spring offsets regardless of multithreaded frame rendering order.
    """
    cfg_map = validate_springs(rig)
    if not cfg_map:
        return SpringTrack(1.0 / hz, {})

    dt = 1.0 / hz
    steps = max(2, int(math.ceil(score.duration * hz)) + 1)
    times = np.arange(steps, dtype=float) * dt
    times = np.minimum(times, score.duration)

    x0 = score.spec["score"][0]["x"]
    xs = np.empty(steps, dtype=float)
    lifts = np.empty(steps, dtype=float)
    facing = np.empty(steps, dtype=float)
    parent_angles = {name: np.empty(steps, dtype=float) for name in cfg_map}

    # Pre-sample base trajectory and each spring bone's parent world rotation.
    for i, t in enumerate(times):
        q = score.at(float(t))
        xs[i] = (q["x"] - x0) / max(1.0, actor_height)
        lifts[i] = q["lift"] / max(1.0, actor_height)
        facing[i] = -1.0 if not pose_at and score.flip_at(float(t)) else 1.0
        travel = xs[i] * facing[i]
        if pose_at:
            mats = pose_at(float(t), q, travel)
        else:
            mats, _ = poses(rig, actor_size, travel, float(t), q["gesture"],
                            offsets=score.angles(float(t)), wrist=score.wrist_at(float(t)),
                            airborne=lifts[i], settle=q["settle"])
        for name in cfg_map:
            parent_name = rig["bones"][name]["parent"]
            pm = mats[parent_name] if parent_name else np.eye(3)
            parent_angles[name][i] = math.degrees(math.atan2(pm[1, 0], pm[0, 0]))

    # Unwrap parent angle curves to avoid +/-180 discontinuities in angular acceleration.
    for name in parent_angles:
        parent_angles[name] = np.degrees(np.unwrap(np.radians(parent_angles[name])))

    # Second derivatives (world linear acceleration & parent angular acceleration).
    def second_diff(arr):
        acc = np.zeros_like(arr)
        if len(arr) >= 3:
            acc[1:-1] = (arr[2:] - 2.0 * arr[1:-1] + arr[:-2]) / (dt * dt)
            acc[0] = acc[1]
            acc[-1] = acc[-2]
        return acc

    ax = np.clip(second_diff(xs), -40.0, 40.0) * facing
    # Screen y points down, so upward lift acceleration gives negative screen ay.
    ay_screen = np.clip(-second_diff(lifts), -40.0, 40.0)

    samples = {}
    for name, cfg in cfg_map.items():
        b = rig["bones"][name]
        dx = b["end"][0] - b["start"][0]
        dy = b["end"][1] - b["start"][1]
        blen = math.hypot(dx, dy) or 1.0
        ux, uy = dx / blen, dy / blen
        rest_world_angle = math.degrees(math.atan2(dy, dx))
        alpha_p = np.clip(second_diff(parent_angles[name]), -2500.0, 2500.0)

        theta = 0.0
        vel = 0.0
        out = np.empty(steps, dtype=float)
        stiffness = cfg["stiffness"]
        damping = cfg["damping"]
        inertia = cfg["inertia"]
        gravity = cfg["gravity"]
        limit = cfg["limit"]

        for i in range(steps):
            out[i] = theta
            # 2D cross product r x F_inertial (F_inertial = (-ax, -ay_screen)).
            # Screen coordinates: +x right, +y down, clockwise rotation is positive.
            cross = uy * ax[i] - ux * ay_screen[i]
            linear_drive = inertia * 55.0 * cross
            angular_drive = -inertia * 0.45 * alpha_p[i]
            # Gravity torque pulls hanging segments gently toward vertical down (+90 deg).
            total_world_rad = math.radians(rest_world_angle + parent_angles[name][i] + theta)
            rest_down_diff = math.cos(total_world_rad)  # sin(90deg - a) = cos(a)
            base_down_diff = math.cos(math.radians(rest_world_angle))
            grav_drive = gravity * 18.0 * (rest_down_diff - base_down_diff)

            ang_acc = -stiffness * theta - damping * vel + linear_drive + angular_drive + grav_drive
            vel += ang_acc * dt
            theta += vel * dt
            if theta > limit:
                theta = limit
                if vel > 0:
                    vel *= -0.25
            elif theta < -limit:
                theta = -limit
                if vel < 0:
                    vel *= -0.25
        samples[name] = out

    return SpringTrack(dt, samples)
