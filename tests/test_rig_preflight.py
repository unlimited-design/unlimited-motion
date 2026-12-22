import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from studio import svg_task
from motion import svg_drivers as mesh
from motion.rig import preset


class RigPreflight(TestCase):
    def test_feet_and_facing(self):
        rig = preset("human")
        for name, x in zip(("hind_shin", "fore_shin"), (.3, .7)):
            rig["bones"][name]["end"] = [x, .95]
        good = dict(method="dwpose-133", facing="front", foot_candidates=[.27, .73], matched_feet=2)
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            mesh._check_human_binding(good.copy(), rig, dest)
            for change in [dict(facing="side"), dict(foot_candidates=[.498]),
                           dict(foot_candidates=[.1, .2]), dict(method="heuristic"),
                           dict(notes=["Opaque canvas."]), dict(matched_feet=1)]:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    mesh._check_human_binding({**good, **change}, rig, dest)
                self.assertFalse(json.loads((dest / "binding.json").read_text())["preflight"]["passed"])

    def test_import_stops_before_director(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100" height="100" fill="white"/><circle cx="50" cy="50" r="20" fill="red"/></svg>'
        for driver in ("rig", "both"):
            body = dict(image_name="test.svg", image_b64=base64.b64encode(svg).decode(),
                        planner="local", driver=driver, kind="human", topic="跳", duration=5)
            with patch("studio.local_model.prerequisites", return_value=[]), TemporaryDirectory() as tmp, patch("studio.svg_models.direct_bones") as director, \
                    patch("motion.autobind.fit", return_value=dict(
                        method="dwpose-133", facing="side", foot_candidates=[.498], matched_feet=2)):
                dest = Path(tmp)
                with self.assertRaisesRegex(ValueError, "正面朝向.*脚底"):
                    svg_task.run(body, svg_task.validate(body), dest, lambda _: None)
                director.assert_not_called()
                self.assertEqual(json.loads((dest / "vector.json").read_text())["rig_cleanup"]["removed_backdrop_elements"], 1)
                self.assertFalse(list(dest.rglob("film.*")))
