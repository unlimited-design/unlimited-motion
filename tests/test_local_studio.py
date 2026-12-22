import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from studio import local_model, local_film, photo_storyboard, web, pipeline


class LocalStudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.image = self.work / "original.png"
        Image.new("RGB", (68, 84), (7, 57, 61)).save(self.image)
        self.story = {"title": "小实验", "shots": [
            {"camera": "photo", "title": "看看照片", "lines": ["你看到了什么？"]}]}

    def test_stride_storyboard_stays_on_cloud(self):
        self.story["shots"][0]["camera"] = "stride"
        with (patch("studio.llm.chat_json", return_value=(self.story, {})) as request,
              patch.object(local_model, "_request", side_effect=AssertionError("SVG only"))):
            plan, _ = photo_storyboard.plan("人物走路", self.image, 1, stride=True)
            messages = request.call_args.kwargs["messages"]
            self.assertIn('"enum": ["stride"]', messages[0]["content"])
            self.assertEqual(messages[-1]["content"][-1]["text"], "人物走路")
            self.assertEqual(plan, self.story)

    def test_untrusted_output_stays_data(self):
        with self.assertRaises(ValueError):
            photo_storyboard.validate(self.story, ["type"], 1)
        self.story["shots"][0]["lines"] = ["[[rate 10]]"]
        with self.assertRaises(ValueError):
            photo_storyboard.validate(self.story, ["photo"], 1)

    def test_digest_is_required(self):
        dest = self.work / next(iter(local_model.FILES))
        dest.write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            local_model.verify(dest)

    def test_exact_pixels_and_missing_eye(self):
        im = Image.open(self.image)
        im.putpixel((34, 42), (1, 2, 3))
        im.save(self.image)
        asset = local_film._asset(self.image, "色块")
        self.assertEqual(asset["pixels"][31*15+15], "#010203")
        self.assertEqual(asset["pixels"][0], "#07393d")
        with self.assertRaisesRegex(ValueError, "无法可靠定位"):
            local_film._asset(self.image, "放大眼睛")

    def test_no_local_fallback(self):
        with (patch("studio.llm.chat_json", side_effect=RuntimeError("unavailable")),
              patch.object(local_model, "_request") as local):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                pipeline.run_pipeline("test", self.work/"film.mp4", image_path=self.image,
                                      image_mode="original", cloud_consent=True, tts_engine="system")
            local.assert_not_called()

    def test_reject_invalid_or_unapproved_settings(self):
        for extra in ({"provider": "typo"}, {"tts": "unknown"}, {"image_mode": "diagram"}, {"provider": "local"}):
            with self.assertRaises(ValueError):
                web._start_generate_job({"topic": "test", **extra})
        with self.assertRaisesRegex(ValueError, "cloud_consent"):
            web._start_generate_job({"topic": "test", "image_b64": "yes"})

    @patch("studio.generation_options.system_voice", return_value="Tingting")
    @patch.dict("os.environ", OPENROUTER_API_KEY="fixture")
    def test_resume_does_not_grant_consent(self, voice):
        with (patch.object(web, "_JOBS", {}), patch.object(web, "RUNS_ROOT", self.work),
              patch.object(web, "_save_jobs_unlocked"), patch.object(web.threading.Thread, "start", lambda t: t.run()),
              patch.object(web, "run_pipeline", side_effect=RuntimeError("stop")) as submit):
            body = {"topic": "原图", "provider": "openrouter", "tts": "system",
                    "image_mode": "original", "approved_services": ["director","vision"], "fps": 25, "shots": 3, "image_name": "image.png",
                    "image_b64": base64.b64encode(self.image.read_bytes()).decode(), "cloud_consent": True}
            job = web._start_generate_job(body)
            with self.assertRaisesRegex(ValueError, "逐项"):
                web._resume_generate_job({"id": job["id"]})
            web._resume_generate_job({"id": job["id"], "approved_services": ["director","vision"],
                                      "cloud_consent": True})
            self.assertEqual(submit.call_count, 2)
            for call in submit.call_args_list:
                self.assertEqual(call.kwargs["provider"], "openrouter")
                self.assertTrue(call.kwargs["cloud_consent"])
                self.assertEqual(call.kwargs["tts_engine"], "system")
                self.assertEqual(call.kwargs["fps"], 25)
                self.assertEqual(call.kwargs["shot_count"], 3)
                self.assertEqual(call.kwargs["image_path"].read_bytes(), self.image.read_bytes())
            folder = submit.call_args.kwargs["image_path"].parent
            (folder / "local-plan.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "结构化成片"):
                web._start_edit_job({"run_dir": web._safe_rel_path(folder), "shot_id": "s01", "note": "不要上传"})
