"""Locomotion track playback and leg measurements for the rig renderer."""
import math

import numpy as np

FEET = ("hind", "fore")
ARMS = ("arm_far", "forearm_far", "arm", "forearm")


class Locomotion:
    """Interpolate one normalized track without rescaling the time axis."""

    def __init__(self, spec):
        self.fps = spec["fps"]
        if spec.get("version") != 1 or type(self.fps) is not int or not 1 <= self.fps <= 240:
            raise ValueError("Unsupported locomotion track version or sample rate")
        self.root = np.asarray(spec["root"], dtype=float)
        n = len(self.root)
        self.stop_frame = spec.get("stop_frame", n - 1)
        if type(self.stop_frame) is not int or not 0 < self.stop_frame < n:
            raise ValueError("Invalid locomotion stop frame")
        self.waist = np.asarray(spec["waist"], dtype=float)
        self.lean = np.asarray(spec["lean"], dtype=float)
        self.hips = np.asarray(spec["hips"], dtype=float)
        self.shoulders = np.asarray(spec["shoulders"], dtype=float)
        self.arms = np.asarray(spec["arms"], dtype=float)
        self.feet = np.asarray(spec["feet"], dtype=float)
        tracks = ((self.root, (n,)), (self.waist, (n,)), (self.lean, (n,)), (self.hips, (2, n, 2)),
                  (self.shoulders, (2, n)), (self.arms, (4, n)), (self.feet, (2, n, 4)))
        if n < 2 or any(x.shape != shape or not np.isfinite(x).all() for x, shape in tracks):
            raise ValueError("Invalid or inconsistent locomotion channels")

    @property
    def duration(self):
        return (len(self.root) - 1) / self.fps

    @property
    def stop_time(self):
        """First frame of the stored standing hold, or the end of a custom clip."""
        return self.stop_frame / self.fps

    def _time(self, time):
        sample = min(len(self.root) - 1, max(0.0, time * self.fps))
        i = min(math.floor(sample), len(self.root) - 2)
        return i, sample - i

    def distance(self, time):
        i, u = self._time(time)
        return float(self.root[i] + (self.root[i + 1] - self.root[i]) * u - self.root[0])

    def pose(self, time):
        i, u = self._time(time)
        return tuple(a + (b - a) * u for a, b in (
            (self.waist[i], self.waist[i + 1]), (self.lean[i], self.lean[i + 1]),
            (self.hips[:, i], self.hips[:, i + 1]), (self.shoulders[:, i], self.shoulders[:, i + 1]),
            (self.arms[:, i], self.arms[:, i + 1]), (self.feet[:, i], self.feet[:, i + 1]),
        ))


def _leg_lengths(rig, size):
    bones = rig["bones"]
    return [sum(np.linalg.norm((np.asarray(bones[name]["end"]) - bones[name]["start"]) * size)
                for name in (leg, leg + "_shin")) for leg in FEET]


def leg_length(rig, size):
    return float(np.mean(_leg_lengths(rig, size)))


def walk_stop_stride_unit(rig, size):
    """Horizontal retarget scale shared by the foot anchors and stage travel."""
    return .72 * min(_leg_lengths(rig, size))
