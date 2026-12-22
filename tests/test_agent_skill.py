"""Exercise the real Skill CLI with an offline test director."""
import base64
import copy
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from motion.io import ROOT, read_json
from studio import agent_director as director, agent_workflow as flow, svg_task, web


def brief(**overrides):
    options = dict(image_name="private-name.svg", kind="object", planner="agent", duration=1,
                   topic="旋转", driver="rig", background="mountain", recognizer="structure",
                   audio="none", aspect="9:16", cloud_consent=True, approved_services=["agent-director"],
                   image_b64=base64.b64encode((ROOT/"assets/cast/compass.svg").read_bytes()).decode())
    return {**options, **overrides}


def sample():
    obj = read_json(director.TEMPLATE)
    obj["score"] = [dict(t=t, x=480, camera=0, zoom=1, lift=0, gesture=t) for t in (0, 1)]
    obj.pop("beacon")
    obj["layers"] = obj["layers"][:1]
    return {"take": obj, "direction": "测试动作"}, {"backend":"fixture"}


class SkillTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for ctx in (patch.object(director, "prerequisites", return_value=[]),
                    patch.object(web, "RUNS_ROOT", self.root), patch.object(web, "_JOBS", {}),
                    patch.object(web, "_JOBS_FILE", self.root/"studio_jobs/jobs.json")):
            ctx.start()
            self.addCleanup(ctx.stop)

    def wait(self, key, status):
        deadline = time.monotonic()+50
        while time.monotonic() < deadline:
            with web._JOBS_LOCK:
                job = web._JOBS[key].copy()
            if job["status"] != "running":
                break
            time.sleep(.05)
        self.assertEqual(job["status"], status, job.get("error"))
        return job

    def test_service_boundary(self):
        self.assertFalse(svg_task.preflight(brief())["services"][0]["image"])
        with self.assertRaisesRegex(ValueError, "授权"):
            svg_task.validate(brief(approved_services=[]))
        with patch.object(director, "prerequisites", return_value=["missing CLI"]):
            with self.assertRaisesRegex(ValueError, "missing CLI"):
                svg_task.validate(brief())
        for bad in [dict(driver="gpt"),dict(kind="multi-object"),dict(recognizer="local"),
                    dict(background="transparent"), dict(audio="foley")]:
            with self.assertRaises(ValueError):
                svg_task.validate(brief(**bad))

    def test_no_untrusted_assets_or_unbounded_zoom(self):
        cfg = svg_task.validate(brief())
        for path in ("file.svg", "builtin:../../private", "https://invalid.example/"):
            obj = sample()[0]["take"]
            obj["layers"][0]["asset"] = path
            with self.assertRaises(ValueError):
                director.validate_take(obj, cfg, director.preset("object"))
        obj = sample()[0]["take"]
        obj["score"][0]["zoom"] = 20
        with self.assertRaises(ValueError):
            director.validate_take(obj,cfg,director.preset("object"))

    @patch.object(director, "invoke", side_effect=lambda _:sample())
    def test_preview_edit_approval_and_sandbox(self, invoke):
        key = web._start_svg_job(brief())["id"]
        first = self.wait(key, "awaiting-review")
        self.assertNotIn("mp4_url", first)
        prompt = invoke.call_args.args[0]
        for word in ["SKILL.md", "LAST-LIGHT", "旋转"]:
            self.assertIn(word, prompt)
        for word in ["private-name", "image_b64", "<svg", "api_key", str(self.root)]:
            self.assertNotIn(word, prompt)
        for name in flow.FILES:
            self.assertTrue(web._agent_asset(key, 1, name).stat().st_size)
        for name in ("state.json", "actor.svg", "../../.env", "director.json"):
            self.assertIsNone(web._agent_asset(key, 1, name))
        self.assertIsNone(web._agent_asset(key, 2, "take.json"))
        rig = read_json(web._agent_asset(key, 1, "rig.json"))
        take = read_json(web._agent_asset(key, 1, "take.json"))
        old = copy.deepcopy(take)
        take["score"][1]["gesture"] = .5
        rig["amplitude"] = .65
        with self.assertRaisesRegex(ValueError, "授权"):
            web._agent_continue(key, dict(action="check", version=1, feedback="改"))
        web._agent_continue(key, dict(action="check", version=1, rig=rig, take=take))
        self.assertEqual(self.wait(key, "awaiting-review")["review_version"], 2)
        self.assertEqual(invoke.call_count, 1)
        self.assertEqual(read_json(web._agent_asset(key, 1, "take.json")), old)
        self.assertEqual(read_json(web._agent_asset(key, 2, "take.json")), take)
        with self.assertRaisesRegex(ValueError, "版本"):
            web._agent_continue(key, dict(action="approve", version=1))
        web._agent_continue(key, dict(action="check",version=2,feedback="再快一点",
                                      cloud_consent=True, approved_services=["agent-revise"]))
        self.assertEqual(self.wait(key, "awaiting-review")["review_version"], 3)
        self.assertIn("再快一点", invoke.call_args.args[0])
        path = web._agent_asset(key, 3, "take.json")
        before = path.read_bytes()
        path.write_bytes(before+b"\n")
        web._agent_continue(key, dict(action="approve", version=3))
        self.assertIn("finish",self.wait(key, "awaiting-review")["error"])
        path.write_bytes(before)
        web._agent_continue(key, dict(action="approve", version=3))
        done = self.wait(key, "ok")
        self.assertTrue(Path(done["out_mp4"]).is_file())
        state = read_json(path.parent/"state.json")
        self.assertEqual(state["reviewed_inputs"],state["film_inputs"])
        self.assertEqual(state["mode"],"approved")

    @patch.object(director, "invoke", side_effect=lambda _:sample())
    def test_one_shot(self, _):
        key = web._start_svg_job(brief(auto=True,aspect="1:1"))["id"]
        result = self.wait(key, "ok")
        ev = read_json(Path(result["out_mp4"]).parent/"evidence.json")
        self.assertEqual(ev["cli"]["mode"], "auto")
        self.assertIsNone(web._agent_asset(key, 1, "action-check.mp4"))
        self.assertEqual(ev["total_frames"], 24)
