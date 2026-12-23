"""Keep the original import path and the new portrait path available together."""
import unittest
from pathlib import Path
import json
from motion.classic import fit, poses
from unlimited_motion import autobind, rig
from unlimited_motion.score import Score
from unlimited_motion.portrait import Portrait

class PortraitCompatibility(unittest.TestCase):
    def test_public_cli(self):
        self.assertIs(fit, autobind.fit)
        self.assertIs(poses, rig.poses)
        self.assertTrue(callable(Portrait))

    def test_take_sizes(self):
        root = Path(__file__).resolve().parents[1]
        take = json.loads((root / "examples/last-light/take.json").read_text())
        for w, h in ((1280,720),(720,960),(720,1280),(720,720)):
            Score(dict(take, width=w, height=h))
        with self.assertRaises(ValueError):
            Score(dict(take, width=721, height=1280))
