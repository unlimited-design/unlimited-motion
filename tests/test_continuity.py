"""Local routing, planning and codegen contracts. No model calls."""
from pathlib import Path
import unittest
from unittest.mock import patch

from studio.codegen import build_shot_codegen_prompt
from studio.diagram import interaction_checks
from studio.pipeline import _track_spec
from studio.planner import plan_storyboard
from studio.scene_vision import scene_route_mode


class ContinuityTests(unittest.TestCase):
    def test_selective_routes(self):
        img = Path("art.png")
        for topic, expected in (
            ("照片中台球慢慢滚进角袋，其他球留在原位", "photo_multi_object"),
            ("小熊把帆船放到池塘里，又从桥的另一边捞起它", "storybook_layered"),
            ("两人从岔路各自出发，把画分别送到两扇窗", "storybook_layered"),
            ("让这个人站在广场上用右手挥两下，脚别挪", None),
            ("人站在门前挥手，不重绘", None),
            ("让这个人边走边挥手", None),
            ("让这个人站在门口不要挥手", None),
            ("解释如何分别画各个分量，再合成波形", None),
            ("保留原照，红球入袋", None),
            ("手提袋放进柜子", None),
        ):
            with self.subTest(topic=topic):
                self.assertEqual(scene_route_mode(topic, img), expected)
                self.assertIsNone(scene_route_mode(topic, None))

    def plan(self, topic, mode, count=None):
        beats = [dict(narration=t, anchor_words=[t[:2]], visual_brief=t, use_input_image=True)
                 for t in ("种下一颗种子", "长成一棵小树")]
        data = dict(title="窗前", theme=dict(bg="#fff", text="#000"), shots=beats,
                    shared_rig={"needed": True}, continuity_request="ignored", standing_wave=True)
        with patch("studio.planner.chat_json", return_value=(data, {})):
            return plan_storyboard(topic, has_image=mode != "none", image_mode=mode,
                                   image_meta={"characters": ["fox"]}, shot_count=count)[0]

    def test_one_program_for_one_event(self):
        for topic, mode in (("绘本故事，两段时间用同一构图", "none"),
                            ("分屏同时停住，再回放", "storybook_layered")):
            plan = self.plan(topic, mode)
            shot, = plan["shots"]
            self.assertFalse(plan["shared_rig"]["needed"])
            self.assertFalse(shot["use_input_image"])
            self.assertEqual(shot["narration"], "种下一颗种子长成一棵小树")
            self.assertEqual(shot["anchor_words"], ["种下", "长成"])
            prompt = build_shot_codegen_prompt(plan=plan, shot=shot, shot_index=0, total_shots=1,
                                                duration=10, anchors={}, safe_area={}, assets_summary={})
            self.assertIn(topic, prompt[-1]["content"])
            self.assertNotIn("standing_wave", plan)

    def test_preserve_explicit_shots_and_unrelated_prompts(self):
        for topic, mode, count in (("童话分屏", "storybook_layered", 2),
                                   ("分屏对比电路", "none", None),
                                   ("保留原照拍摄两段时间", "cutout", None)):
            plan = self.plan(topic, mode, count)
            self.assertEqual(len(plan["shots"]), 2)
            self.assertTrue(plan["shared_rig"]["needed"])
            self.assertNotIn("continuity_request", plan)

    def test_semantic_checks_are_opt_in_for_new_plans(self):
        self.assertEqual(interaction_checks("蓝球落地反弹入筐"), ["bounce"])
        self.assertEqual(interaction_checks("左钩吊起箱，右钩同时放箱，最后放到对面"), ["unhook"])
        self.assertEqual(interaction_checks("球不要弹地，直接进筐"), [])
        self.assertEqual(interaction_checks("双钩放稳箱子但不脱钩"), [])
        shot = dict(tracks={"ball": "move"})
        plan = dict(diagram={"request": "蓝球落地反弹"})
        self.assertNotIn("interactions", _track_spec(plan, shot))
        plan["diagram"]["interactions"] = ["bounce"]
        self.assertEqual(_track_spec(plan, shot)["interactions"], ["bounce"])
