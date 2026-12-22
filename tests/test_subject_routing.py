from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image, ImageDraw

from studio.assets import prepare_local_asset, subject_hint
from studio.character_anim import ArticulatedSpeaker, _draw_face_variant
from studio.illustrate import craft_illustration_prompt
from motion.rig import check_rig


class SubjectRouting(TestCase):
    def test_nonhuman_subject_never_requests_face(self):
        with TemporaryDirectory() as directory, patch("studio.speaker_rig.detect_face_rig") as detect:
            root = Path(directory)
            photo = root / "source.png"
            Image.new("RGB", (732, 637), "white").save(photo)
            for topic, kind in [("让图里这只狗沿草地边的小路向右走", "animal"),
                                ("让图里的小螃蟹第一次去看海，保留它的壳色、钳子形状和原画风格。", "animal"),
                                ("小猫走到女孩身边", "animal"), ("让小车向右开", "object")]:
                self.assertEqual(subject_hint(topic), kind)
                asset = prepare_local_asset(photo, root, auto_matte=False, subject_kind=kind)
                self.assertIsNone(asset["face_rig"])
            detect.assert_not_called()
            self.assertEqual(subject_hint("让穿黄外套的人牵着小狗走"), "human")

    def test_face_variant_works_without_cv2(self):
        img = Image.new("RGBA", (120, 120), (240, 205, 185, 255))
        ImageDraw.Draw(img).line((48, 72, 72, 72), fill=(50, 25, 25, 255), width=2)
        face_rig = {"mouth": {"x": 0.5, "y": 0.6, "rx": 0.12, "ry": 0.05}}
        with patch.dict(sys.modules, {"cv2": None}):
            out = _draw_face_variant(img, face_rig, blink=False, viseme="talk_a")
        self.assertEqual(out.size, (120, 120))

    def test_animal_prompt_does_not_require_human_pose(self):
        with patch("studio.illustrate.chat_json", return_value=(
                {"seedream_prompt": "白底小狗", "subject_kind": "human"}, {})) as call:
            info, _ = craft_illustration_prompt("这只狗向右走")
            self.assertEqual(info["subject_kind"], "animal")
            self.assertNotIn("A-pose", call.call_args.kwargs["messages"][0]["content"])

    def test_human_framing_uses_supported_rig(self):
        with TemporaryDirectory() as directory, patch("motion.autobind.fit_raster"), \
                patch("motion.actor.Actor") as actor:
            actor.return_value.size = (200, 200)
            for size, upper in [((732, 637), True), ((527, 840), False)]:
                photo = Path(directory) / "person.png"
                Image.new("RGB", size).save(photo)
                rig = ArticulatedSpeaker(photo).rig
                check_rig(rig)
                self.assertEqual(rig["kind"], "human")
                self.assertEqual(rig.get("framing") == "upper-body", upper)
                self.assertEqual("hind" in rig["bones"], not upper)
