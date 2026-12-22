import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from studio import creative, web


class CreativeTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", OPENROUTER_API_KEY="creative-test-key")
        env.start()
        self.addCleanup(env.stop)
        buf = io.BytesIO()
        tags = PngImagePlugin.PngInfo()
        tags.add_text("location", "private")
        Image.new("RGBA", (24, 16), (120, 100, 90, 0)).save(buf, "PNG", pnginfo=tags)
        self.raw = buf.getvalue()
        self.body = dict(preset="paper", topic="窗花", provider=creative.llm.PROVIDER,
                         cloud_consent=True, image_b64="data:image/png;base64," + base64.b64encode(self.raw).decode())
        self.receipt = dict(provider=creative.llm.PROVIDER, requested_model=creative.llm.MODEL_ID,
                            actual_model=creative.llm.MODEL_ID, finish_reason="stop")
        self.js = "const TRACKS={}; function render(t,p){}"

    def test_presets_and_reference(self):
        self.assertEqual(set(creative.PRESETS), {"paper", "drawing", "painter", "storybook", "free"})
        for preset in creative.PRESETS:
            cfg, raw = creative.validate(dict(self.body, preset=preset))
            self.assertEqual(cfg["preset"], preset)
            self.assertEqual(raw, self.raw)
            png = creative.reference(raw)
            with Image.open(io.BytesIO(png)) as image:
                self.assertNotIn("location", image.info)
                self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
            with patch.object(creative.llm, "chat_complete", return_value=(self.js, self.receipt.copy())) as llm:
                source, receipt = creative.generate(png, preset, "窗花")
                self.assertEqual(source, self.js)
                args = llm.call_args.kwargs
                self.assertIn(creative.PRESETS[preset][1], args["messages"][0]["content"])
                self.assertEqual(creative.ARM in args["messages"][0]["content"], preset == "painter")
                self.assertIn(base64.b64encode(png).decode(), str(args["messages"][1]))
                self.assertEqual(receipt["actual_model"], creative.llm.MODEL_ID)

    def test_reject_before_submission(self):
        for bad in (dict(cloud_consent=1), dict(provider="unexpected"), dict(preset=[]), dict(preset="other"),
                    dict(topic="  "), dict(topic="x"*2001), dict(image_b64="PHN2Zy8+"), dict(image_b64="!!")):
            with self.subTest(bad=bad.keys()), self.assertRaises(ValueError):
                creative.validate(dict(self.body, **bad))
        with patch.object(creative, "LIMIT", 10), self.assertRaises(ValueError):
            creative.validate(self.body)

    def photo_body(self, raw):
        return dict(self.body, image_b64="data:image/jpeg;base64," + base64.b64encode(raw).decode())

    def multi_jpeg(self, xmp=b"", count=2, *, app2=b"", aux_size=(30, 20)):
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "private"
        aux = Image.new("RGB", aux_size, "blue")
        aux.encoderinfo = {"xmp": xmp, "exif": b""}
        if app2:
            aux.encoderinfo["extra"] = b"\xff\xe2" + (2 + len(app2)).to_bytes(2, "big") + app2
        buf = io.BytesIO()
        Image.new("RGB", (60, 40), "red").save(
            buf, "MPO", save_all=True, exif=exif, append_images=[aux] * (count - 1))
        return buf.getvalue()

    def test_hdr_jpeg_uses_only_oriented_primary(self):
        raw = self.multi_jpeg(b'<x>urn:com:apple:photo:2020:aux:hdrgainmap</x>')
        _, accepted = creative.validate(self.photo_body(raw))
        self.assertEqual(accepted, raw)
        png = creative.reference(accepted)
        with Image.open(io.BytesIO(png)) as result:
            self.assertEqual((result.format, result.size, result.n_frames), ("PNG", (40, 60), 1))
            self.assertGreater(result.getpixel((10, 10))[0], 230)
            self.assertFalse(result.getexif())
            self.assertNotIn("xmp", result.info)
        with patch.object(creative, "PIXEL_LIMIT", 2399), self.assertRaisesRegex(ValueError, "像素"):
            creative.validate(self.photo_body(raw))
        with self.assertRaises(ValueError):
            creative.validate(self.photo_body(raw[:-12]))

    def test_gain_map_markers_and_auxiliary_limit(self):
        iso = b"urn:iso:std:iso:ts:21496:-1\x00"
        for opts in ({"app2": iso}, {"xmp": b"http://ns.apple.com/HDRGainMap/1.0/"},
                     {"xmp": b"http://ns.adobe.com/hdr-gain-map/1.0/"}):
            with self.subTest(opts=opts):
                creative.validate(self.photo_body(self.multi_jpeg(**opts)))
        with patch.object(creative, "PIXEL_LIMIT", 2400), self.assertRaisesRegex(ValueError, "像素"):
            creative.validate(self.photo_body(self.multi_jpeg(app2=iso, aux_size=(61, 40))))

    def test_only_hdr_multiframe_photos_are_accepted(self):
        for raw in (self.multi_jpeg(), self.multi_jpeg(app2=b"unrelated"),
                    self.multi_jpeg(b'urn:com:apple:photo:2020:aux:hdrgainmap', 3)):
            with self.assertRaisesRegex(ValueError, "静态"):
                creative.validate(self.photo_body(raw))
        for fmt in ("PNG", "WEBP"):
            buf = io.BytesIO()
            Image.new("RGB", (20, 20), "red").save(
                buf, fmt, save_all=True, append_images=[Image.new("RGB", (20, 20), "blue")])
            with self.subTest(fmt=fmt), self.assertRaisesRegex(ValueError, "静态"):
                creative.validate(self.photo_body(buf.getvalue()))

    def test_no_fallback_or_raw_errors(self):
        for bad in (dict(actual_model="other"), dict(provider="other"), dict(finish_reason="length")):
            with patch.object(creative.llm, "chat_complete", return_value=(self.js, dict(self.receipt, **bad))) as llm:
                with self.assertRaises(RuntimeError):
                    creative.generate(self.raw, "free", "test")
                llm.assert_called_once()
        with patch.object(creative.llm, "chat_complete", side_effect=RuntimeError("HTTP 403 private")):
            with self.assertRaisesRegex(RuntimeError, "403") as error:
                creative.generate(self.raw, "free", "test")
            self.assertNotIn("private", str(error.exception))

    def test_queue_library_privacy(self):
        def fake_render(folder, preset, progress):
            self.assertEqual((folder/"model.js").read_text(), self.js)
            film = folder/"film.mp4"
            film.write_bytes(b"test")
            return film, {}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (patch.multiple(web, RUNS_ROOT=root, _JOBS={}, _JOBS_FILE=root/"jobs.json"),
                  patch.object(creative, "generate", return_value=(self.js, self.receipt)),
                  patch.object(creative, "render", side_effect=fake_render),
                  patch.object(web.threading, "Thread") as thread):
                job = web._start_svg_job(self.body, creative_mode=True)
                thread.call_args.kwargs["target"]()
                entry = web._JOBS[job["id"]]
                self.assertEqual(entry["status"], "ok", entry.get("error"))
                self.assertEqual(entry["actual_model"], creative.llm.MODEL_ID)
                self.assertEqual(web._scan_runs()[0]["title"], self.body["topic"])
                folder = root/"studio_jobs"/job["id"]
                self.assertEqual({f.name for f in folder.iterdir()}, {"film.mp4", "evidence.json"})
                for path in (folder/"evidence.json", root/"jobs.json"):
                    self.assertNotIn("image_b64", json.dumps(json.loads(path.read_text())))

    def test_private_artifacts(self):
        for subpath in ("creative-test/model.js", "creative-test/evidence.json", "svg-test/input.png",
                        "x/../creative-test/evidence.json"):
            handler = object.__new__(web.StudioHandler)
            handler.headers = {"Host": "127.0.0.1:8765"}
            handler.path = "/media/studio_jobs/" + subpath
            with patch.object(handler, "send_error") as error:
                handler.do_GET()
                self.assertEqual(error.call_args.args[0], 403)

    def test_standalone_ffmpeg_requires_video_only_and_all_frames(self):
        header = "Stream #0:0(und): Video: h264 (High), yuv420p, 1280x720, 30 fps, 30 tbr"
        with (patch.object(creative.shutil, "which", return_value=None),
              patch.object(creative.subprocess, "run") as decoder):
            result = decoder.return_value
            result.stderr = header
            result.stdout = "frame=32\nframe=360\nprogress=end\n"
            self.assertEqual(creative.verify_film("film.mp4"), "ffmpeg-decode")
            for invalid in (header + "\nStream #0:1: Audio: aac", header.replace("30 fps", "24 fps")):
                result.stderr = invalid
                with self.assertRaises(RuntimeError):
                    creative.verify_film("film.mp4")
            result.stderr = header
            result.stdout = "frame=359\nprogress=end\n"
            with self.assertRaises(RuntimeError):
                creative.verify_film("film.mp4")
