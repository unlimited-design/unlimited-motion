"""Local alpha-fitted wave binding, with no external calls."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from studio import pipeline
from studio.standing_wave import bind_wave, wave_request


class WaveTests(unittest.TestCase):
    topic = "让穿外套的人站在广场上，用右手挥两下再放下，脚别挪。"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "ref.png"
        im = Image.new("RGBA", (140, 400))
        d = ImageDraw.Draw(im)
        d.ellipse((43, 0, 97, 80), "wheat")
        d.rectangle((12, 80, 128, 156), "teal")
        d.rectangle((0, 125, 21, 230), "teal")
        d.rectangle((118, 125, 139, 230), "teal")
        d.rectangle((26, 150, 113, 399), "gray")
        im.save(self.path)

    def test_both_arms_and_counts(self):
        for side, n in [("右手挥一下", 1), ("左手挥三次", 3), ("挥手两次", 2)]:
            rig = bind_wave(self.path, wave_request("人物站在公园" + side))
            self.assertEqual((rig["left"], rig["count"]), ("左" in side, n))
            self.assertTrue(rig["sy"] < rig["ey"] < rig["edge"][-1][1])
        self.assertEqual(pipeline.resolve_image_mode("人物原地挥手"), "cutout")
        for topic in ("人站在原地别挥手", "人物边走边挥手", "原地双手挥手", "人背对镜头原地挥手"):
            self.assertIsNone(wave_request(topic))

    def test_no_separation_no_binding(self):
        Image.new("RGBA", (140, 400), "white").save(self.path)
        self.assertIsNone(bind_wave(self.path, wave_request(self.topic)))

    def test_auto_only(self):
        with patch("studio.speaker_rig.detect_face_rig", return_value=None), \
                patch.object(pipeline, "plan_storyboard", side_effect=StopIteration) as planner:
            for mode in ("auto", "cutout"):
                with self.assertRaises(StopIteration):
                    pipeline.run_pipeline(self.topic, self.folder / "out.mp4", image_path=self.path,
                                          image_mode=mode, cloud_consent=True)
                meta = planner.call_args.kwargs["image_meta"]
                self.assertEqual("standing_wave" in meta, mode == "auto")
