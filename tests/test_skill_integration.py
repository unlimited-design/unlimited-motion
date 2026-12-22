"""Check the public Skill, shared solvers and both shell entry points."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from motion import classic
from motion.cli import autobind, rig

ROOT = Path(__file__).resolve().parents[1]


class SkillIntegrationTests(unittest.TestCase):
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
            for args, commands in ((["--help"], ("install", "make", "finish", "check", "doctor", "setup-model")),
                                   (["studio", "--help"], ("--port", "--host"))):
                result = subprocess.run([ROOT / "scripts/motion", *args], cwd=directory, env=env,
                                        capture_output=True, text=True, timeout=30, check=True)
                for command in commands:
                    self.assertIn(command, result.stdout)
