import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from unlimited_motion.io import ROOT, read_json, write_json
from unlimited_motion.render import Stage
from unlimited_motion.staging import Capsule, require_gap, require_visible_join, segment_distance, spatial_reach
from unlimited_motion.workflow import prepare


class StagingTests(unittest.TestCase):
    def test_crossing_and_parallel_sleeves_include_thickness(self):
        upper = Capsule((0,0), (12,12), 2)
        opposite = Capsule((0,12), (12,0), 2)
        with self.assertRaisesRegex(ValueError, 'signing at 2.000s'):
            require_gap([upper], [opposite], 1, label='signing', time=2)
        self.assertEqual(segment_distance((0,0),(2,0),(4,0),(6,0)), 2)
        self.assertEqual(segment_distance((0,0),(0,0),(-1,0),(1,0)), 0)
        self.assertEqual(Capsule((0,0),(7,0),3).gap(Capsule((0,8),(7,8),2)),3)

    def test_reach_in_depth_shortens_projection_without_stretch(self):
        front = (43,36,73)
        a,b,c = spatial_reach((0,0,0), front, 80, 75, (30,110,-14))
        self.assertAlmostEqual(math.dist(a,b),80)
        self.assertAlmostEqual(math.dist(b,c),75)
        self.assertEqual(c,front)
        self.assertLess(math.dist(b[:2],c[:2]),70)
        with self.assertRaisesRegex(ValueError,'reachable'):
            spatial_reach(a,(400,0,0),80,75,(0,90,0))
        with self.assertRaisesRegex(ValueError,'pole'):
            spatial_reach(a,(60,0,0),80,75,(12,0,0))

    def test_hand_on_front_of_trousers_separated_from_arm(self):
        matte=Image.new('L',(36,12))
        pen=ImageDraw.Draw(matte)
        pen.rectangle((2,3,32,8),fill=255)
        require_visible_join(matte,(5,6),(30,6),label='left hand',time=1)
        pen.rectangle((17,0,23,11),fill=0)
        with self.assertRaisesRegex(ValueError,'disconnected'):
            require_visible_join(matte,(5,6),(30,6),label='left hand',time=1)

    def test_native_preview_and_film_apply_timed_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            s=read_json(ROOT/'examples/last-light/take.json')
            s['clearances']=[dict(bones=['arm','forearm'],radii=[.02,.02],gap=.01,during=[.1,.5])]
            write_json(p/'take.json',s)
            job=prepare(p/'job','human',take=p/'take.json')
            for check in (True,False):
                stage=Stage(job,(320,180),check=check)
                stage.frame(0)
                with self.assertRaisesRegex(ValueError,'arm / forearm at 0.200s'):
                    stage.frame(.2)
