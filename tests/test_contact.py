import math
import unittest

import numpy as np

from unlimited_motion.contact import GripFrame, attachment_origin, direct, reach
from unlimited_motion.io import ROOT, read_json
from unlimited_motion.rig import mapped, poses, preset
from unlimited_motion.score import Score


class ContactTests(unittest.TestCase):
    def test_fixed_lengths_through_centerline_and_unreachable_goals(self):
        root = (3, 2)
        previous = None
        for x in range(-10, 11):
            target = (x, 40)
            pose = reach(root, target, 30, 28, 1)
            self.assertAlmostEqual(math.dist(root, pose.joint), 30)
            self.assertAlmostEqual(math.dist(pose.joint, pose.tip), 28)
            self.assertLess(math.dist(target, pose.tip), 1e-8)
            if previous is not None:
                self.assertLess(math.dist(pose.joint, previous), 2)
            previous = pose.joint
        for target in ((3, 2), (3, 300)):
            pose = reach(root, target, 30, 28, 1, flexion=(8, 150))
            self.assertAlmostEqual(math.dist(pose.joint, pose.tip), 28)
            self.assertGreater(math.dist(pose.tip, target), 1)
        folded = reach(root, root, 30, 30, -1)
        self.assertAlmostEqual(math.dist(folded.joint, folded.tip), 30)
        self.assertAlmostEqual(math.dist(folded.tip, root), 0)

    def test_grip_fits_distinct_contact_and_preserves_handedness(self):
        pair = ((-31, 22), (7, -10))
        for mirror in (False, True):
            prop = GripFrame((853, 311), -14, .7, mirror)
            landmarks = tuple(prop.point(p) for p in pair)
            grip = GripFrame.fit(pair, landmarks, scale=.7, mirror=mirror)
            for point in (*pair, (20, 2)):
                np.testing.assert_allclose(grip.point(point), prop.point(point), atol=1e-9)
        with self.assertRaisesRegex(ValueError, "disagree"):
            GripFrame.fit(pair, ((80, 20), (80, 24)))
        with self.assertRaisesRegex(ValueError, "distinct"):
            GripFrame.fit((pair[0], pair[0]), ((80, 20), (80, 20)))

    def test_free_arm_drives_grip_under_tilt_and_scale(self):
        for angle in (-21, 0, 37):
            pose = direct((401, 303), 95, 107, 54, angle - 80)
            socket = (-25, 29)
            origin = np.array(attachment_origin(pose.tip, socket, 1.17, angle))
            a = math.radians(angle)
            rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            np.testing.assert_allclose(origin + rotation @ socket * 1.17, pose.tip)

    def test_score_wrist_hits_target_under_moving_parent_without_elbow_flip(self):
        spec = read_json(ROOT / "examples/last-light/take.json")
        spec["wrist_track"] = {"keys": [[0,.68,.50], [.9,.79,.37], [1.5,.79,.37]], "bend": 1}
        score, rig = Score(spec), preset("human")
        size = (120, 200)
        for t in np.linspace(0, 1.5, 37):
            wrist = score.wrist_at(t)
            mats, pins = poses(rig, size, .2, t, .7, {"body": 11}, wrist)
            shoulder = mapped(mats["arm"], pins["arm"][0])
            elbow = mapped(mats["arm"], pins["arm"][1])
            tip = mapped(mats["forearm"], pins["forearm"][1])
            np.testing.assert_allclose(tip, np.array(wrist[0])*size)
            np.testing.assert_allclose(elbow, mapped(mats["forearm"], pins["forearm"][0]))
            dx, dy = tip - shoulder
            ex, ey = elbow - shoulder
            self.assertGreater(dx*ey-dy*ex, 0)
        with self.assertRaisesRegex(ValueError, "out of reach at 2.000s"):
            poses(rig, size, 0, 2, 0, wrist=((.99,.01), 1))
        spec["bone_tracks"] = {"forearm": [[0, 4]]}
        with self.assertRaisesRegex(ValueError, "owns"):
            Score(spec)
