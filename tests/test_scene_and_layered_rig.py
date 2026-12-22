"""Unit tests for photo multi-object, stateful storybook routing, and layered SVG IK rigs."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from studio.auto_stride import wants_stride
from studio.layered_rig import (
    HUMAN_ORDER,
    QUADRUPED_ORDER,
    animal_interaction,
    build_layered_rig,
    configure_animal,
    validate_layered_human,
    validate_layered_quadruped,
)
from studio.scene_vision import scene_route_mode


class SceneRoutingTests(unittest.TestCase):
    def setUp(self):
        self.dummy = Path("dummy.png")

    def test_photo_multi_object_routes(self):
        obj05 = "用照片里的湖面和码头做一段动画。左下方船排里，选船头完整入画且最靠下的两艘敞篷木船：更靠画面下沿的一艘先向右驶出，拉开距离后另一艘再跟上。其他木船不离开停泊位置，保持原镜头。"
        obj08 = "以照片为第一帧。让中央载着红箱和深蓝箱的高拱行李车向左前方转弯，右前方的低栏空推车同时向画面中间滚。交错时空车从载货车前方经过，两车不相撞；最后各自停稳，左后方另一辆高拱车不动。"
        self.assertEqual(scene_route_mode(obj05, self.dummy), "photo_multi_object")
        self.assertEqual(scene_route_mode(obj08, self.dummy), "photo_multi_object")

    def test_storybook_stateful_routes(self):
        pic03 = "让戴红围巾的小刺猬用图中那把黄色伞走过小水洼。开头别马上撑开，先伸爪接一滴雨，再慢慢打开伞。"
        pic06 = "让小机器人带着画红星的茶杯去面包店，茶杯不小心磕裂。店主用一圈金色线修好它，最后机器人给店主倒第一杯茶。"
        pic10 = "从图里断掉的蓝风筝开始：猫头鹰以为小鼠弄丢了红线；切到小鼠视角回放同一阵风，显示它其实把线拴在树根上护住了风筝。两位最后用同一根线修好风筝，轮流放飞。"
        self.assertEqual(scene_route_mode(pic03, self.dummy), "storybook_layered")
        self.assertEqual(scene_route_mode(pic06, self.dummy), "storybook_layered")
        self.assertEqual(scene_route_mode(pic10, self.dummy), "storybook_layered")

    def test_locomotion_and_eye_not_hijacked(self):
        hum01 = "让图里穿黄外套的人沿公园步道从左走到右，到长椅旁停下来，镜头别动。"
        hum03 = "让穿蓝外套的人在跑道白线前先站住，用三步从慢走加速成小跑，再跑过画面中一块蓝色路牌；镜头保持侧拍。"
        ani01 = "让图里这只狗沿草地边的小路向右走，闻一下路旁的花，再停住，不要把照片里的背景跟狗一起移动。"
        ani03 = "让图里的长颈鹿走到树边，先低头从一根近处细枝下穿过去，再抬头够它上方的叶子。"
        eye = "把这张猫照片推到眼睛放大看像素格。"
        for t in (hum01, hum03, ani01, ani03):
            self.assertIsNone(scene_route_mode(t, self.dummy))
            self.assertTrue(wants_stride(t), f"wants_stride should be True for: {t}")
        self.assertIsNone(scene_route_mode(eye, self.dummy))


class LayeredRigValidationTests(unittest.TestCase):
    def _human_sample(self, hair_back="<path d='M0,0 L-10,30' fill='#222'/>"):
        layers = {k: "<rect x='-5' y='0' width='10' height='40' fill='#334155'/>" for k in HUMAN_ORDER}
        layers["hairBack"] = hair_back
        return {
            "rig": {
                "thigh": 96,
                "shin": 96,
                "upperArm": 65,
                "forearm": 65,
                "shoulder": [0, -129],
                "neck": [3, -142],
                "hairTie": [-18, -26],
                "shoeBottom": 17,
                "toeX": 39,
                "heelX": -15,
            },
            "stride_per_height": 0.56,
            "layers": layers,
        }

    def _quadruped_sample(self):
        layers = {k: "<rect x='-6' y='0' width='12' height='50' fill='#b45309'/>" for k in QUADRUPED_ORDER}
        return {
            "species": "giraffe",
            "rig": {
                "bodyY": -220,
                "frontHip": [68, -190],
                "hindHip": [-74, -190],
                "frontUpper": 95,
                "frontLower": 95,
                "hindUpper": 95,
                "hindLower": 95,
                "pawBottom": 12,
                "neckBase": [92, -235],
                "headOffset": [30, -155],
                "tailBase": [-98, -222],
            },
            "stride_per_height": 0.48,
            "layers": layers,
        }

    def test_valid_human_with_and_without_ponytail(self):
        res1 = validate_layered_human(self._human_sample())
        self.assertEqual(res1["kind"], "layered_human")
        res2 = validate_layered_human(self._human_sample(hair_back=""))
        self.assertEqual(res2["layers"]["hairBack"], "")

    def test_valid_quadruped(self):
        res = validate_layered_quadruped(self._quadruped_sample())
        self.assertEqual(res["kind"], "layered_quadruped")
        self.assertEqual(res["species"], "giraffe")

    def test_quadruped_hips_round_trip_at_reach_limits(self):
        sample = self._quadruped_sample()
        sample["rig"].update(frontUpper=150, frontLower=150, hindUpper=25, hindLower=25, pawBottom=29)
        actor = validate_layered_quadruped(sample)
        self.assertEqual(actor["rig"]["frontHip"], [68, -320])
        self.assertEqual(actor["rig"]["hindHip"], [-74, -77.5])
        self.assertEqual(validate_layered_quadruped(actor), actor)

    def test_quadruped_rejects_out_of_bounds_hips_before_and_after_normalization(self):
        for side in ("front", "hind"):
            with self.subTest(side=side, case="input"):
                sample = self._quadruped_sample()
                sample["rig"][side + "Hip"][1] = -320.01
                with self.assertRaisesRegex(ValueError, side + "Hip"):
                    validate_layered_quadruped(sample)
            for length, paw in ((200, 36), (150, 29.01)):
                with self.subTest(side=side, length=length, paw=paw):
                    sample = self._quadruped_sample()
                    sample["rig"].update({side + "Upper": length, side + "Lower": length, "pawBottom": paw})
                    with self.assertRaisesRegex(ValueError, side + "Hip"):
                        validate_layered_quadruped(sample)

    def test_quadruped_retries_invalid_reach_before_caching(self):
        invalid = self._quadruped_sample()
        invalid["rig"].update(frontUpper=200, frontLower=200, pawBottom=36)
        valid = self._quadruped_sample()
        with tempfile.TemporaryDirectory() as tmp, \
             patch("studio.layered_rig.encode_image_data_uri", return_value=("img", 40, 30)), \
             patch("studio.layered_rig.chat_json", side_effect=[(invalid, {}), (valid, {})]) as draw:
            actor, _ = build_layered_rig(Path("animal.jpg"), Path(tmp), "长颈鹿走路", kind="animal")
            self.assertEqual(draw.call_count, 2)
            self.assertIn("frontUpper", draw.call_args.kwargs["messages"][-1]["content"])
            cached = json.loads((Path(tmp) / "layered_rig.json").read_text())
            self.assertEqual(cached, validate_layered_quadruped(valid))
            self.assertEqual(validate_layered_quadruped(cached), actor)

    def test_quadruped_repeated_invalid_reach_leaves_no_cache(self):
        invalid = self._quadruped_sample()
        invalid["rig"].update(hindUpper=200, hindLower=200, pawBottom=36)
        with tempfile.TemporaryDirectory() as tmp, \
             patch("studio.layered_rig.encode_image_data_uri", return_value=("img", 40, 30)), \
             patch("studio.layered_rig.chat_json", return_value=(invalid, {})) as draw:
            with self.assertRaisesRegex(ValueError, "hindHip"):
                build_layered_rig(Path("animal.jpg"), Path(tmp), "长颈鹿走路", kind="animal")
            self.assertEqual(draw.call_count, 2)
            self.assertFalse((Path(tmp) / "layered_rig.json").exists())

    def test_leap_requests_only_art_used_by_renderer(self):
        sample = self._quadruped_sample()
        keys = ("tail", "body", "neck", "head")
        sample["layers"] = {k: sample["layers"][k] for k in keys}
        with tempfile.TemporaryDirectory() as tmp, \
             patch("studio.layered_rig.encode_image_data_uri", return_value=("img", 40, 30)), \
             patch("studio.layered_rig.chat_json", return_value=(sample, {})) as draw:
            actor, receipt = build_layered_rig(Path("tiger.jpg"), Path(tmp), "白虎跳过圆木",
                                               kind="animal", interaction="leap")
            draw.assert_called_once()
            system = draw.call_args.kwargs["messages"][0]["content"]
            for unused in set(QUADRUPED_ORDER) - set(keys):
                self.assertNotIn(unused, system)
            self.assertEqual(tuple(actor["layers"]), keys)
            self.assertEqual(receipt["art_layers_returned"], 4)
            self.assertEqual(actor["rig"]["frontUpper"], 95)
        with self.assertRaises(ValueError):
            validate_layered_quadruped(sample)
        for key in keys:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_layered_quadruped(dict(sample, layers={**sample["layers"], key: ""}), interaction="leap")

    def test_only_explicit_animal_contacts_get_specialized_rigs(self):
        for topic, mode in (
            ("大象停下来用鼻子甩水", "splash"),
            ("长颈鹿低头从枝下穿过", "underpass"),
            ("白虎小跑跳过圆木，不要裁掉尾巴", "leap"),
            ("白虎小跑，不要跳过圆木", None),
            ("大象走到湖边", None),
            ("小狗跳过圆木", None),
        ):
            self.assertEqual(animal_interaction(topic), mode)
        for mode, flag in (("underpass", "requiresPass"), ("leap", "whiteTigerLeap")):
            actor = validate_layered_quadruped(self._quadruped_sample(), interaction=mode)
            self.assertIn(mode, configure_animal(actor, mode))
            self.assertTrue(actor[flag])

    def test_trunk_root_and_color_are_checked_before_render(self):
        sample = self._quadruped_sample()
        sample["rig"].update(trunkRoot=[55, 14], trunkRadius=24, trunkColor="#775a49")
        actor = validate_layered_quadruped(sample, interaction="splash")
        self.assertIn("splash", configure_animal(actor, "splash"))
        self.assertEqual(actor["rig"]["trunk"]["root"], [55, 14])
        for field, invalid in (("trunkColor", "url(#bad)"), ("trunkRoot", [0, 200]), ("trunkRadius", -1)):
            original = sample["rig"][field]
            sample["rig"][field] = invalid
            with self.assertRaises(ValueError):
                validate_layered_quadruped(sample, interaction="splash")
            sample["rig"][field] = original

    def test_rejects_unsafe_svg(self):
        bad = self._human_sample()
        bad["layers"]["torso"] = "<script>alert(1)</script>"
        with self.assertRaises(ValueError):
            validate_layered_human(bad)


class StyleAndVoiceRoutingTests(unittest.TestCase):
    def test_minimax_voice_inference(self):
        from studio.tts import (
            MINIMAX_DEFAULT_VOICE,
            MINIMAX_FEMALE_MATURE_VOICE,
            MINIMAX_FEMALE_SWEET_VOICE,
            resolve_minimax_voice,
        )

        self.assertEqual(
            resolve_minimax_voice("采用Q版西装女讲师出镜讲解，配中文女声旁白"),
            MINIMAX_FEMALE_SWEET_VOICE,
        )
        self.assertEqual(
            resolve_minimax_voice("由女讲师出镜科普物理原理，配女声旁白"),
            MINIMAX_FEMALE_MATURE_VOICE,
        )
        self.assertEqual(
            resolve_minimax_voice("为什么天空是蓝色的"),
            MINIMAX_DEFAULT_VOICE,
        )
        self.assertEqual(
            resolve_minimax_voice("配中文女声旁白", voice="male-qn-qingse"),
            "male-qn-qingse",
        )

    def test_illustrate_style_regex(self):
        from studio.pipeline import _ILLUSTRATE_STYLE_RE

        self.assertIsNotNone(_ILLUSTRATE_STYLE_RE.search("采用Q版西装女讲师出镜讲解"))
        self.assertIsNotNone(_ILLUSTRATE_STYLE_RE.search("卡通插画风格讲解静夜思"))
        self.assertIsNone(_ILLUSTRATE_STYLE_RE.search("用照片里的猫放大看眼睛像素"))


if __name__ == "__main__":
    unittest.main()
