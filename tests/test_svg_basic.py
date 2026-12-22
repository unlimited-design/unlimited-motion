"""The preset route needs no director, credentials or model cache."""
import base64
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from studio import svg_task
from motion import classic, presets
from motion.score import Score

SVG = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 90 150">
    <circle cx="43" cy="32" r="25"/><ellipse cx="44" cy="81" rx="32" ry="41"/>
    <rect x="22" y="90" width="16" height="55"/><rect x="46" y="90" width="16" height="55"/>
</svg>"""
JOB = dict(planner="basic", preset="hop", kind="animal", image_name="subject.svg",
           image_b64=base64.b64encode(SVG).decode(), duration=1, audio="none")


class BasicTests(unittest.TestCase):
    def test_import_uses_original_engine_without_models(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PATH": os.environ["PATH"]}, clear=True), \
                patch("studio.local_model.prerequisites", side_effect=AssertionError), \
                patch("studio.local_model._request", side_effect=AssertionError), \
                patch("motion.metal.prerequisites", side_effect=AssertionError), \
                patch("motion.svg_drivers.request", side_effect=AssertionError), \
                patch("motion.svg_drivers.run_svg_layers", side_effect=AssertionError), \
                patch.object(classic, "poses", wraps=classic.poses) as solver:
            root = Path(tmp)
            self.assertEqual(svg_task.preflight(JOB), {"services": [], "errors": []})
            cfg = svg_task.validate(JOB)
            movie, ev = svg_task.run(JOB, cfg, root, lambda _: None)
            self.assertTrue(movie.stat().st_size)
            self.assertGreaterEqual(solver.call_count, 30)
            self.assertEqual(ev["cloud_services"], [])
            self.assertEqual(ev["topic"], "小跳后落地")
            self.assertEqual(ev["route"]["solver"], "classic")
            self.assertEqual(ev["total_frames"], 30)
            self.assertEqual(ev["render_stats"]["binding"], "front-paw-mesh")
            self.assertFalse((root / "recognition.json").exists())
            self.assertFalse((root / "reference.png").exists())
            self.assertEqual(json.loads((root / "rig.json").read_text())["solver"], "classic")
            self.assertEqual(json.loads((root / "binding.json").read_text())["surface"], "actor.svg")
            take = json.loads((root / "take.json").read_text())
            self.assertEqual(take["layers"][0]["asset"], "studio-plate.svg")
            self.assertGreater(Score(take).at(.49)["lift"], 0)

    def test_input_services_still_need_consent_and_configuration(self):
        photo = dict(JOB, image_name="a.jpg")
        with patch("motion.metal.prerequisites", return_value=[]) as q8, \
                patch("studio.local_model.prerequisites", side_effect=AssertionError):
            self.assertEqual(svg_task.validate(photo)["engine"], "mlx-q8")
            q8.assert_called_once()
            for engine, ids in (("qianfan", ["svg-qianfan"]), ("gpt-6.3", ["svg-vector"])):
                with patch.dict(os.environ, {"OPENROUTER_API_KEY": "", "QIANFAN_API_KEY": ""}):
                    req = dict(photo, engine=engine)
                    self.assertEqual([s["id"] for s in svg_task.preflight(req)["services"]], ids)
                    with self.assertRaisesRegex(ValueError, "授权"):
                        svg_task.validate(req)
                    with self.assertRaisesRegex(ValueError, "API_KEY"):
                        svg_task.validate(dict(req, cloud_consent=True, approved_services=ids))
            req = dict(photo, stylize=True, illustration_model="seedream-4.5")
            self.assertEqual([s["id"] for s in svg_task.preflight(req)["services"]], ["svg-seedream"])

    def test_conflicting_or_unknown_options_rejected(self):
        for edit in [dict(preset=""), dict(preset="wave"), dict(preset=["hop"]), dict(topic="随意跳舞"),
                     dict(kind="multi-object"), dict(driver="gpt"), dict(driver="both"),
                     dict(recognizer="local"), dict(recognizer="openrouter"), dict(planner="local")]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                svg_task.preflight(dict(JOB, **edit))

    def test_all_takes_are_valid_and_return_to_rest(self):
        for kind, actions in presets.PRESETS.items():
            for name, label in actions.items():
                for duration in range(1, 16):
                    with self.subTest(kind=kind, name=name, duration=duration):
                        req = dict(JOB, kind=kind, preset=name, duration=duration, topic=label)
                        self.assertEqual(svg_task.validate(req)["driver"], "rig")
                        plan = presets.choreography(kind, name, duration, 300)
                        score = self._score(plan)
                        self.assertEqual(score.duration, duration)
                        self.assertEqual(score.at(0)["lift"], score.at(duration)["lift"])
                        self.assertTrue(all(v == 0 for v in score.angles(duration).values()))
                        self.assertTrue(score.channels or any(row["lift"] for row in plan["score"]))

    def test_contact_phases_and_timing(self):
        for duration in range(1, 16):
            plan = presets.choreography("animal", "hop", duration, 300, seated=True)
            score = self._score(plan)
            track = [score.at(i/30)["lift"] for i in range(duration*30)]
            i = track.index(max(track))
            self.assertLess(min(track[:i]), -20)
            self.assertGreater(track[i], 25)
            self.assertLess(min(track[i:]), -20)
            self.assertEqual(track[-1], 0)
            self.assertEqual(sum(a <= 0 < b for a,b in zip(track, track[1:])), 1)
            self.assertNotIn("actor_scale", plan)

    @staticmethod
    def _score(plan):
        return Score(dict(version=1, width=540, height=960, fps=30, actor_height=300,
                          ground=450, foot_anchor=1, transparent_bg=True, **plan))
