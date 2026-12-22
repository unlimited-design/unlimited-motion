"""Exercise files loaded on demand by the Studio renderers and source package."""
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

from studio import RUNNER_DIR
from studio.web import STATIC_DIR
from motion.look import _layers_for
from motion.rig import ensure_hair_spring_bone, preset, check_rig
from motion.score import asset_path

ROOT = Path(__file__).resolve().parents[1]


class LayoutTests(unittest.TestCase):
    def test_animated_hair_and_mountain_plates(self):
        rig = preset("human")
        ensure_hair_spring_bone(rig)
        check_rig(rig)
        self.assertIn("hair_back", rig["springs"])
        layers = _layers_for("mountain", "full", None, None)
        self.assertEqual(len(layers), 6)
        for layer in layers:
            self.assertTrue(asset_path(layer["asset"], ROOT).is_file(), layer)

    def test_creative_solver(self):
        tracks = {key: [[0, 0], [12, 1]] for key in ("head", "body", "arm", "forearm", "hand")}
        proc = subprocess.run([sys.executable, "-m", "motion.sample", "sample"],
                              input=json.dumps(tracks), text=True, capture_output=True,
                              check=True, cwd=ROOT, timeout=20)
        self.assertEqual(len(json.loads(proc.stdout)["poses"]), 360)
        self.assertIn("motion.sample", (RUNNER_DIR / "creative.mjs").read_text())

    def test_source_package(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "studio.tar.gz"
            subprocess.run([sys.executable, ROOT / "scripts/package_studio.py", target],
                           cwd=folder, check=True, timeout=30)
            with tarfile.open(target) as archive:
                names = set(archive.getnames())
                self.assertEqual(archive.getmember("scripts/motion").mode, 0o755)
                self.assertIn(".env.example", names)
                for name in ("requirements-cli.txt", "scripts/infer_metal_q8.py", "README.md",
                             "motion/cli/actor.py", "motion/cli/autobind.py", "motion/cli/rig.py"):
                    self.assertIn(name, names)
                self.assertEqual([n for n in names if n.startswith("examples/")], ["examples/last-light/take.json"])
                for name in ("SKILL.md", "assets/editor.html", "docs/format.md", "motion/cli/workflow.py"):
                    self.assertIn(name, names)
                self.assertFalse(any(name.startswith(("tests/", "project/")) for name in names))
                for module in ("__init__", "sample", "metal", "svg_drivers"):
                    self.assertIn(f"motion/{module}.py", names)
                self.assertFalse(any(".env" in Path(name).parts or name.startswith("runs/") for name in names))
                for path in [STATIC_DIR / "index.html", *RUNNER_DIR.glob("*.mjs"),
                             *ROOT.glob("assets/world/*.svg"), ROOT / "scripts/remove_background.swift"]:
                    self.assertIn(path.relative_to(ROOT).as_posix(), names)
