import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from motion import auto_rig as rig


class AutoRigTests(unittest.TestCase):
    def setUp(self):
        self.p = np.full((17, 2), 30.0)
        for side, x in enumerate((20, 40)):
            self.p[5 + side] = x, 10
            self.p[11 + side] = x, 40
            self.p[13 + side] = x, 60
            self.p[15 + side] = x, 80

    def test_skin_layers_keep_torso_separate_from_animal_limbs(self):
        rgba = np.full((48, 48, 4), 255, dtype=np.uint8)
        points = np.zeros((17, 2))
        points[5:8] = [(24, 12), (24, 24), (24, 40)]
        allocation = np.zeros((48, 48), dtype=int)
        allocation[12:41, 20:29] = 4
        with patch.object(rig, "weights", return_value=allocation):
            layers = rig.skin_layers(rgba, points, "animal")
        self.assertEqual([chain for chain, _, _ in layers], [None, (5, 6, 7)])
        for (_, crop, (x, y)), alpha in zip(layers, (0, 255)):
            self.assertEqual(crop[24 - y, 24 - x, 3], alpha)

    def test_hanging_fingers_follow_wrist_without_claiming_thigh(self):
        self.p[7:11] = [(8, 20), (52, 20), (8, 40), (52, 40)]
        mask = np.zeros((90, 60), bool)
        mask[20:55, 6:12] = mask[20:55, 49:55] = True
        mask[40:83, 16:45] = True
        labels = rig.weights(self.p, "human", 60, 90, mask)
        bones = rig.segments("human")
        self.assertEqual(bones[labels[54, 11]], (7, 9))
        self.assertEqual(bones[labels[54, 49]], (8, 10))
        self.assertEqual(bones[labels[54, 16]], (11, 13))
        mask[45, 12:16] = True
        labels = rig.weights(self.p, "human", 60, 90, mask)
        self.assertEqual(bones[labels[54, 16]], (11, 13))
        self.assertEqual(bones[labels[54, 11]], (11, 13))

    def test_single_subject(self):
        with patch.object(rig, "model") as model:
            for classes in ([2], [0, 16]):
                model.return_value.return_value = ([[0]*4]*len(classes), classes)
                with self.assertRaises(ValueError):
                    rig.detect(Image.new("RGB", (64, 64)))

    def test_missing_outline(self):
        warnings = rig.inspect_pose("human", self.p, np.ones(17), np.zeros((100, 80, 4)))
        self.assertTrue(any("轮廓" in warning for warning in warnings))

    def test_march(self):
        self.assertEqual(rig.facing("human", self.p), "front")
        frames = list(rig.motion(self.p, "human", "front"))
        self.assertEqual(len(frames), 96)
        self.assertLessEqual(rig.preflight(self.p, frames, "human")["slip_px"], 1)

    def test_march_moves_towards_stance_foot_with_opposite_arm(self):
        self.p[7:11] = [(14, 27), (46, 27), (14, 45), (46, 45)]
        frames = list(rig.motion(self.p, "human", "front"))
        for frame, foot, arm, trailing in [(17, 15, 9, 10), (29, 16, 10, 9)]:
            q, plant = frames[frame]
            self.assertEqual(plant, [foot])
            np.testing.assert_allclose(q[foot], self.p[foot])
            self.assertLess(abs(q[11:13, 0].mean() - q[foot, 0]), 10)
            self.assertLess(q[arm, 1], q[trailing, 1])
        for idx in (0, -1):
            np.testing.assert_allclose(frames[idx][0], self.p)

    def test_unsafe_plant(self):
        q = self.p.copy()
        q[15] += (3, 10)
        checks = rig.preflight(self.p, [(self.p, [15]), (q, [15])], "human")
        self.assertGreater(checks["slip_px"], 1)
        self.assertGreater(checks["stretch"], .18)
        self.assertEqual(checks["floor_px"], 10)
        q[15] = np.nan
        with self.assertRaises(ValueError):
            rig.preflight(self.p, [(q, [])], "human")

    def test_pose_retry_only_on_empty(self):
        with patch.object(rig, "model") as model:
            model.return_value.side_effect = [
                ([], []), ([[150, 150, 200, 200]], [16]),
                (np.array([self.p+150]), np.ones((1, 17))),
            ]
            _, kind, _, points, _, box = rig.detect(Image.new("RGB", (64, 64)))
            self.assertEqual(kind, "animal")
            np.testing.assert_allclose(points, self.p)
            np.testing.assert_allclose(box, [0, 0, 50, 50])

    def test_shape_and_rest_spacing(self):
        p = self.p.copy()
        for x, (i, j, k) in zip((70, 80, 20, 30), rig.CHAINS["animal"]):
            p[[i, j, k]] = [[x, 20], [x, 40], [x+3, 60]]
        self.assertEqual(rig.gait_for(p, "animal", "left"), "paw")
        p[[7, 10, 13, 16], 1] = 95
        self.assertEqual(rig.gait_for(p, "animal", "right"), "long")
        frames = list(rig.motion(p, "animal", "right"))
        for q, plant in (frames[0], frames[-1]):
            self.assertEqual(set(plant), {7, 10, 13, 16})
            self.assertAlmostEqual(q[16, 0]-q[13, 0], 10)

    def test_retry_stretch(self):
        info = dict(kind="human", view="right", warnings=[])
        with patch.object(rig, "preflight") as check:
            check.side_effect = [dict(slip_px=0, floor_px=0, stretch=x) for x in (.24, .09)]
            rig.plan_gait(self.p, info)
        self.assertEqual(info["attempts"][-1]["step_scale"], .8)
        self.assertFalse(info["warnings"])

    def test_detached_mask(self):
        mask = np.zeros((64, 64), np.uint8)
        mask[:32, :32] = 1
        self.assertEqual(rig.detached_fraction(mask), 0.)
        mask[48:, 48:] = 1
        self.assertAlmostEqual(rig.detached_fraction(mask), .2)
