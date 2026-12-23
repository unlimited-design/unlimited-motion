import unittest

import numpy as np
from PIL import Image, ImageDraw

from motion.character_anim import ArticulatedSpeaker


class TestFaceBlend(unittest.TestCase):
    def test_lips_follow_ink_and_share_face_lighting(self):
        actor = ArticulatedSpeaker.__new__(ArticulatedSpeaker)
        actor.base_flat = Image.new("RGBA", (120, 120), (252, 222, 205, 255))
        ImageDraw.Draw(actor.base_flat).line((44, 56, 76, 56), (110, 45, 38), width=2)
        actor.face_rig = {"mouth": {"x": .5, "y": .5, "rx": .15}, "skin_color": "#fdd5c3"}
        for bg in ("#102030", "#fcfcfc"):
            actor.theme = {"bg": bg}
            actor.variant_cache = {}
            rest = np.asarray(actor._get_face_variant(False, "rest"))
            for shape in ("talk_a", "talk_e", "talk_wide", "wow"):
                frame = np.asarray(actor._get_face_variant(False, shape))
                np.testing.assert_array_equal(frame[:, :40], rest[:, :40])
                np.testing.assert_array_equal(frame[:, 82:], rest[:, 82:])
                np.testing.assert_array_equal(frame[:, :, 3], rest[:, :, 3])
                self.assertLess(frame[56, 60, 1], 100)
                if shape == "wow":
                    self.assertLess(abs(int(frame[56, 44, 1])-int(rest[56, 20, 1])), 12)
