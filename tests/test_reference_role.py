from unittest import TestCase
from unittest.mock import patch

from studio.planner import plan_storyboard


class TestReferenceRole(TestCase):
    def plan(self, kind, role, enabled):
        shot = dict(narration="红球开始滚动", anchor_words=["红球"], visual_brief="球桌",
                    image_role=role, use_input_image=enabled)
        data = dict(title="球桌", theme=dict(bg="#fff", text="#000"), shots=[shot])
        with patch("studio.planner.chat_json", return_value=(data, {})) as model:
            plan_storyboard("红球进袋", has_image=True, image_mode="illustrate",
                            image_meta={"subject_kind": kind, "palette": ["#dd0000"]})
        return shot, model.call_args.kwargs["messages"][1]["content"]

    def test_reference_has_no_duplicate(self):
        shot, prompt = self.plan("object", "reference", True)
        self.assertFalse(shot["use_input_image"])
        self.assertIn("#dd0000", shot["visual_brief"])
        self.assertNotIn("真人参考照", prompt)

    def test_actors_and_legacy(self):
        self.assertTrue(self.plan("animal", "actor", False)[0]["use_input_image"])
        self.assertTrue(self.plan("human", "reference", True)[0]["use_input_image"])
        self.assertTrue(self.plan("object", None, True)[0]["use_input_image"])
