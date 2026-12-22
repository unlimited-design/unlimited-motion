"""Offline SVG routing, permissions and evidence. No cloud calls or installed models required."""
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from studio import svg_models, svg_task
from motion import backend, metal, svg_motion_ai

SAMPLE = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 120"><g id="head"><circle cx="40" cy="24" r="20"/></g></svg>'
LOCAL = dict(engine="mlx-q8", planner="local", recognizer="local", kind="animal",
             duration=5, image_name="test.jpg", image_b64="YQ==", topic="sample")


class Choices(unittest.TestCase):
    def setUp(self):
        for ctx in (patch("studio.local_model.prerequisites", return_value=[]),
                    patch.object(metal, "prerequisites", return_value=[]),
                    patch("studio.agent_director.prerequisites", return_value=[]),
                    patch.dict(os.environ, dict(OPENROUTER_API_KEY="test", QIANFAN_API_KEY="test"))):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_cartesian_product(self):
        for engine, recognizer, planner, driver in itertools.product(
                *(svg_task.OPTIONS[k] for k in ("engine", "recognizer", "planner", "driver"))):
            if planner == "basic":  # The preset + rig path has a separate contract.
                continue
            with self.subTest(combo=(engine, recognizer, planner, driver)):
                body = dict(LOCAL, engine=engine, recognizer=recognizer, planner=planner, driver=driver)
                if planner == "agent":
                    body.update(audio="score", background="mountain")
                    if recognizer != "structure" or driver != "rig":
                        with self.assertRaisesRegex(ValueError, "Agent Skill"):
                            svg_task.preflight(body)
                        continue
                scopes = {s["id"] for s in svg_task.preflight(body)["services"]}
                self.assertEqual("agent-director" in scopes, planner == "agent")
                self.assertEqual("svg-qianfan" in scopes, engine == "qianfan")
                self.assertEqual("svg-vector" in scopes, engine == "gpt-6.3")
                self.assertEqual("svg-recognition" in scopes, recognizer == "openrouter")
                self.assertEqual("svg-director" in scopes, planner == "openrouter")
                body.update(cloud_consent=bool(scopes), approved_services=sorted(scopes))
                cfg = svg_task.validate(body)
                self.assertEqual([cfg[key] for key in ("engine", "recognizer", "planner", "driver")],
                                 [engine, recognizer, planner, driver])
                for missing in scopes:
                    with self.assertRaisesRegex(ValueError, "授权"):
                        svg_task.validate(dict(body, approved_services=list(scopes - {missing})))

    def test_offline_import_and_consent(self):
        with patch.dict(os.environ, dict(OPENROUTER_API_KEY="", QIANFAN_API_KEY="")):
            self.assertEqual(svg_task.preflight(LOCAL), dict(services=[], errors=[]))
            body = dict(LOCAL, image_name="test.SVG", engine="qianfan", stylize=True)
            self.assertEqual(svg_task.validate(body)["engine"], "import")
            req = dict(body, planner="openrouter")
            check = svg_task.preflight(req)
            self.assertFalse(check["services"][0]["image"])
            self.assertIn("OPENROUTER_API_KEY", check["errors"][0])
            with self.assertRaisesRegex(ValueError, "授权"):
                svg_task.validate(dict(req, cloud_consent=True))
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                svg_task.validate(dict(req, cloud_consent=True, approved_services=["svg-director"]))

    def test_style_scoped_to_selected_service(self):
        body = dict(LOCAL, stylize=True)
        self.assertEqual(svg_task.preflight(body)["services"][0]["id"], "svg-seedream")
        with self.assertRaisesRegex(ValueError, "授权"):
            svg_task.validate(dict(body, illustration_model="seedream-4.5",
                                   cloud_consent=True, approved_services=["unrelated"]))

    def test_fail_closed(self):
        with patch.object(metal, "prerequisites", return_value=["No Q8"]), \
                patch("motion.api.trace") as remote:
            with self.assertRaisesRegex(ValueError, "No Q8"):
                svg_task.validate(LOCAL)
            with self.assertRaisesRegex(RuntimeError, "No Q8"):
                backend.trace(Path("absent"), "mlx-q8")
            remote.assert_not_called()


class ModelTests(unittest.TestCase):
    def test_installer_manifest(self):
        files = metal.manifest()
        self.assertEqual(set(k for k in files if k.endswith(".safetensors")), set(metal.SHARDS))
        self.assertEqual(len(metal.SHARDS), 7)
        self.assertTrue(all(len(v) == 64 for v in files.values()))

    def test_wrong_model_and_truncation_rejected(self):
        for model, finish in (("wrong", "stop"), (svg_models.MODEL, "length")):
            response = dict(model=model, choices=[dict(finish_reason=finish, message=dict(content="{}"))])
            with patch("studio.local_model._request", return_value=response), self.assertRaises(RuntimeError):
                svg_models.recognize(SAMPLE, LOCAL, "test")

    def test_motion_model_dispatch(self):
        frames = dict(keys=[dict(at=0, value=0), dict(at=40, value=-6), dict(at=100, value=0)])
        for mode, channel in (("layers", "head.rotate_deg"), ("bones", "head")):
            reply = dict(model=svg_models.MODEL, choices=[dict(finish_reason="stop",
                         message=dict(content=json.dumps(dict(tracks=[dict(channel=channel, **frames)]))))])
            with patch("studio.local_model._request", return_value=reply), \
                    patch("motion.svg_drivers.request") as remote:
                if mode == "layers":
                    plan, receipt = svg_models.direct_layers(SAMPLE, prompt="歪头", duration=5,
                                      aspect="9:16", bg_style="studio", kind="animal", analysis=None)
                    self.assertEqual(plan["part_motions"]["head"]["rotate_deg"][1], [.4, -6])
                else:
                    plan, receipt = svg_models.direct_bones(dict(bones={"head": {}}, duration=5))
                    self.assertEqual(plan["bone_tracks"]["head"][1], [2, -6])
                self.assertEqual(receipt["actual"], svg_models.MODEL)
                self.assertEqual(len(receipt["response_sha256"]), 64)
                remote.assert_not_called()

    def test_local_tile_tracing(self):
        from PIL import Image
        tiles = ((80, 40), [(0, 0, 40, 40, "a"), (40, 0, 80, 40, "b")])
        with tempfile.TemporaryDirectory() as tmp, patch.object(svg_motion_ai, "_detect_object_tiles", return_value=tiles), \
                patch.object(backend, "trace", return_value=(SAMPLE, {"precision": "q8"})) as trace, \
                patch("motion.api.trace") as remote:
            path = Path(tmp) / "sheet.png"
            Image.new("RGB", tiles[0]).save(path)
            data, meta = svg_motion_ai.image_to_svg_tiled(path, engine="mlx-q8", per_object=True)
            self.assertEqual(trace.call_count, 2)
            self.assertEqual(len(meta["receipts"]), 2)
            self.assertEqual(len(svg_motion_ai.summarize_svg_for_director(data)["layers"]), 2)
            remote.assert_not_called()


class VectorSkinTests(unittest.TestCase):
    def test_reused_fur_and_shared_outline(self):
        from motion.svg_skin import HeadSkin
        from motion.io import raster
        import numpy as np
        src = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 200">
          <defs><g id="tuft"><path d="M0 0 L8 0 L8 5 L0 5Z" fill="red"/></g></defs>
          <g id="body"><path d="M20 20L80 20L80 190L20 190Z"/></g>
          <g id="head"><path d="M20 20L80 20L80 80L20 80Z" fill="orange"/></g>
          <g id="fur"><use href="#tuft" transform="translate(35 28) rotate(5) scale(1 1)"/></g>
          </svg>"""
        rig = svg_motion_ai.summarize_svg_for_director(src, analysis=dict(target="head", bbox=[200,100,800,400]))["part_rig"]
        skin = HeadSkin(src, rig)
        def render(deg):
            doc = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 200">'+skin.pose(deg,0)+'</svg>'
            return np.asarray(raster(doc.encode(), 200, 400))
        start, peak = render(0), render(10)
        self.assertTrue(np.array_equal(start[240:], peak[240:]))
        self.assertTrue(np.array_equal(start, render(0)))
        def red_x(img):
            y,x = np.where((img[:,:,0] > 190) & (img[:,:,1] < 50) & (img[:,:,3] > 128))
            return x.mean()
        self.assertGreater(red_x(peak)-red_x(start), 9)
        self.assertGreater(int(start[44, 42, 3]), 230)
        self.assertEqual(int(peak[44, 42, 3]), 0)

    def test_authored_head_does_not_need_skin(self):
        rig = svg_motion_ai.summarize_svg_for_director(SAMPLE, analysis=dict(target="head", bbox=[100,50,900,500]))["part_rig"]
        self.assertNotIn("head_region", rig)
        self.assertEqual(rig["slots"]["head_part"], ["head"])


class MixedFlowTests(unittest.TestCase):
    def test_cloud_recognition_local_timing(self):
        recognition = dict(target="head", isolated=True, description="test pose", bbox=[250, 50, 750, 370])
        data = dict(tracks=[dict(channel="head.rotate_deg",
                                 keys=[dict(at=0, value=0), dict(at=60, value=9), dict(at=100, value=0)])])
        output = dict(model=svg_models.MODEL, choices=[dict(finish_reason="stop",
                      message=dict(content=json.dumps(data)))])
        with patch("motion.svg_drivers.request", return_value=(recognition, {})) as cloud, \
                patch("studio.local_model._request", return_value=output) as local:
            analysis, _ = svg_models.recognize(SAMPLE, dict(LOCAL, recognizer="openrouter"), "tilt")
            plan, route = svg_models.direct_layers(SAMPLE, prompt="tilt", duration=4, aspect="3:4",
                                                   bg_style="dark", kind="animal", analysis=analysis)
            self.assertIn("data:image/png", str(cloud.call_args))
            self.assertEqual(cloud.call_count, 1)
            self.assertIn("test pose", str(local.call_args))
            self.assertEqual(plan["part_motions"]["head"]["rotate_deg"][1], [.6, 9])
            self.assertEqual(route["actual"], svg_models.MODEL)

    def test_cloud_planner_only_sends_summary(self):
        from motion import svg_drivers
        analysis = dict(target="head", isolated=True, description="local description", bbox=[250, 50, 750, 370])
        response = dict(model=svg_drivers.TEXT, choices=[dict(finish_reason="stop", message=dict(
            content=json.dumps(dict(part_motions=dict(head=dict(rotate_deg=[[0,0],[.5,9],[1,0]]))))))])
        with patch.dict(os.environ, OPENROUTER_API_KEY="test"), \
                patch.object(svg_motion_ai, "post_studio_json", return_value=response) as send, \
                patch("studio.local_model._request") as offline:
            plan, route = svg_motion_ai.direct_svg_motion_with_gpt(SAMPLE, "歪头", analysis=analysis)
            self.assertIn("local description", send.call_args.args[0])
            self.assertNotIn("data:image", send.call_args.args[0])
            self.assertNotIn("<svg", send.call_args.args[0])
            self.assertEqual(route["actual"], svg_drivers.TEXT)
            self.assertEqual(plan["part_motions"]["head"]["rotate_deg"][1], [.5,9])
            offline.assert_not_called()

    def test_both_drivers_keep_the_requested_model(self):
        from motion import svg_drivers
        with tempfile.TemporaryDirectory() as tmp, patch.object(svg_drivers, "run_svg_rig") as rig, \
                patch.object(svg_drivers, "run_svg_layers") as layers, patch.object(svg_drivers.subprocess, "run"):
            root = Path(tmp)
            (root/"film.mp4").write_bytes(b"fixture")
            rig.return_value = root/"rig/film.mp4", {}
            layers.return_value = root/"layers/film.mp4", dict(total_duration=1, total_frames=30)
            svg_drivers.run_svg_drivers(SAMPLE, root, "both", lambda s:None, kind="animal",
                                        director=svg_models, analysis={"target":"head"})
            for call in (rig, layers):
                self.assertIs(call.call_args.kwargs["director"], svg_models)
                self.assertEqual(call.call_args.kwargs["analysis"], {"target":"head"})
