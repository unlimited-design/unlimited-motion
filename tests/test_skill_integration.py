"""Check the public Skill, shared solvers and both shell entry points."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from motion import classic
from unlimited_motion import autobind, rig

ROOT = Path(__file__).resolve().parents[1]


class SkillIntegrationTests(unittest.TestCase):
    def test_engine_interface_v1(self):
        manifest = json.loads((ROOT / "motion/interface.json").read_text())
        self.assertEqual(manifest["version"], 1)
        self.assertTrue({"make", "check", "finish"}.issubset(manifest["commands"]))
        self.assertTrue({"rig.json", "take.json", "state.json"}.issubset(manifest["formats"]))
        self.assertEqual(manifest["runtime"], "runtime/js")
        for name in ("eye_lens", "subject_svg", "track_audit", "walk"):
            self.assertTrue((ROOT / manifest["runtime"] / f"{name}.mjs").is_file(), name)

    def test_shared_solver(self):
        self.assertIs(classic.poses, rig.poses)
        self.assertIs(classic.fit, autobind.fit)

    def test_public_examples(self):
        for name in ("SKILL.md", "agents/openai.yaml", "docs/format.md", "assets/cast/courier.svg",
                     "examples/last-light/take.json", "examples/sweet-dreams/binding.html",
                     "examples/metal-buoy/buoy.png", "examples/mountain-greeting/rig.json",
                     "docs/media/last-light.mp4", "scripts/infer_cuda.py", "scripts/infer_metal.py",
                     "scripts/infer_metal_q8.py"):
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertTrue(os.access(ROOT / "Run-Metal.command", os.X_OK))

    def test_launch_outside_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(PATH=os.environ["PATH"], HOME=directory, MOTION_PYTHON=sys.executable,
                       PYTHONDONTWRITEBYTECODE="1")
            for args, commands in ((["--help"], ("install", "make", "finish", "check", "doctor", "setup-model")),):
                result = subprocess.run([ROOT / "scripts/motion", *args], cwd=directory, env=env,
                                        capture_output=True, text=True, timeout=30, check=True)
                for command in commands:
                    self.assertIn(command, result.stdout)
