import json
import tempfile
import threading
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from studio.auto_stride import wants_pickup, wants_stride
from studio.layered_rig import build_layered_rig
from studio.pipeline import run_pipeline


class StudioStride(TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.actor = self.root / "actor.png"
        Image.new("RGB", (80, 60)).save(self.actor)

    def _generate(self, **kwargs):
        return run_pipeline("小狗向右走", self.root/"test.mp4", image_path=self.actor,
                            cloud_consent=True, **kwargs)

    def test_planner_failure_never_falls_back_or_submits_again(self):
        with patch("studio.pipeline.build_layered_rig",
                   return_value=(dict(kind="layered_quadruped", stride_per_height=.5), {})), \
             patch("studio.pipeline.plan_storyboard", side_effect=ValueError("invalid plan")) as plan, \
             patch("studio.auto_stride.prepare") as fallback:
            with self.assertRaisesRegex(ValueError, "invalid plan"):
                self._generate()
            plan.assert_called_once()
            fallback.assert_not_called()
            self.assertFalse((self.root/"storyboard.json").exists())

    def test_failed_rig_discards_speculative_plan_and_replans_from_actual_asset(self):
        with patch("studio.pipeline.build_layered_rig", side_effect=ValueError("invalid art")), \
             patch("studio.auto_stride.prepare", return_value=(
                 dict(kind="animal", stride=.3), dict(warnings=[]))), \
             patch("studio.pipeline.prepare_local_asset", return_value=dict(
                 width=20, height=40, aspect=.5, palette=[], matted_transparent=True,
                 subject_kind="animal", face_rig=None)), \
             patch("studio.pipeline.plan_storyboard", side_effect=[
                 ({"shots": []}, {"stage": "planner"}), RuntimeError("second plan"),
             ]) as plan:
            with self.assertRaisesRegex(RuntimeError, "second plan"):
                self._generate()
            self.assertEqual([(c.kwargs["image_meta"]["auto_stride"], c.kwargs["image_meta"]["width"])
                              for c in plan.call_args_list], [("layered_quadruped", 80), ("animal", 20)])

    def test_resume_skips_both_cached_calls(self):
        folder = self.root/"assets/layered_rig"
        folder.mkdir(parents=True)
        (folder/"layered_rig.json").write_text(json.dumps(dict(kind="layered_quadruped", stride_per_height=.5)))
        (self.root/"storyboard.json").write_text(json.dumps(dict(shots=[dict(id="shot_01", narration="test")])))
        with patch("studio.pipeline.build_layered_rig") as draw, \
             patch("studio.pipeline.plan_storyboard") as plan, \
             patch("studio.pipeline.synthesize_shot_audio", side_effect=RuntimeError("stop at audio")):
            with self.assertRaisesRegex(RuntimeError, "stop at audio"):
                self._generate(resume=True)
            plan.assert_not_called()
            draw.assert_not_called()

    def test_single_worker_keeps_serial_order(self):
        order = []

        def art(*args, **kwargs):
            order.append("draw")
            return dict(kind="layered_quadruped", stride_per_height=.5), {}

        def storyboard(*args, **kwargs):
            order.append("plan")
            raise RuntimeError("stop at storyboard")

        with patch("studio.pipeline.build_layered_rig", side_effect=art), \
             patch("studio.pipeline.plan_storyboard", side_effect=storyboard):
            with self.assertRaisesRegex(RuntimeError, "stop at storyboard"):
                self._generate(max_workers=1)
        self.assertEqual(order, ["draw", "plan"])

    def test_fresh_layered_plan_overlaps_art_without_changing_binding(self):
        for topic, actor, stride, shots, expected in (
            ("白虎跳过圆木", "animal", "layered_quadruped", None, 1),
            ("女孩向右走", "human", "layered_human", 2, 2),
        ):
            gate = threading.Barrier(2, timeout=3)

            def art(*args, **kwargs):
                gate.wait()
                return dict(kind=stride, stride_per_height=.5, interaction=kwargs["interaction"]), {}

            def storyboard(*args, **kwargs):
                gate.wait()
                self.assertEqual(kwargs["image_mode"], "cutout")
                self.assertEqual(kwargs["shot_count"], expected)
                meta = kwargs["image_meta"]
                self.assertEqual((meta["subject_kind"], meta["auto_stride"], meta["width"]), (actor, stride, 80))
                return dict(shots=[{"id": "shot_01", "narration": "test"}]), {}

            with self.subTest(topic=topic), tempfile.TemporaryDirectory() as tmp, \
                 patch("studio.pipeline.build_layered_rig", side_effect=art), \
                 patch("studio.pipeline.plan_storyboard", side_effect=storyboard) as plan, \
                 patch("studio.pipeline.synthesize_shot_audio", side_effect=RuntimeError("stop at audio")):
                folder = Path(tmp)
                Image.new("RGB", (80, 60)).save(folder / "actor.jpg")
                with self.assertRaisesRegex(RuntimeError, "stop at audio"):
                    run_pipeline(topic, folder/"test.mp4", image_path=folder/"actor.jpg",
                                 cloud_consent=True, shot_count=shots)
                plan.assert_called_once()
                saved = json.loads((folder / "storyboard.json").read_text())
                self.assertTrue(saved["shots"][0]["use_input_image"])
                self.assertFalse(saved["shared_rig"]["needed"])

    def test_pickup_request(self):
        for topic in ("弯腰拾起地上的手提袋", "女孩拿起桌上的水杯", "男孩拎起箱子", "pick up a lantern"):
            self.assertTrue(wants_pickup(topic))
        for topic in ("走过箱子", "不要捡起手套", "提起精神", "提起脚", "don't pick up the toy"):
            self.assertFalse(wants_pickup(topic))

    def test_pickup_without_walking_does_not_silently_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch("studio.pipeline.build_layered_rig", side_effect=RuntimeError("rig missing")), \
             patch("studio.auto_stride.prepare") as fallback:
            folder = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "rig missing"):
                run_pipeline("女孩弯腰拿起桌上的水杯", folder/"test.mp4", image_path=folder/"actor.png",
                             cloud_consent=True, image_mode="auto")
            fallback.assert_not_called()

    def test_pickup_requests_a_distinct_closed_hand_before_caching(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch("studio.layered_rig.encode_image_data_uri", return_value=("local", 20, 30)), \
             patch("studio.layered_rig.chat_json", return_value=({}, {})) as draw, \
             patch("studio.layered_rig.validate_layered_human", side_effect=[
                 {"layers": {"nearSleeve": "open", "nearGrip": "open"}},
                 {"layers": {"nearSleeve": "open", "nearGrip": "closed"}},
             ]):
            folder = Path(tmp)
            rig, _ = build_layered_rig(folder/"actor.png", folder, "女孩拎起灯笼", kind="human")
            self.assertEqual(draw.call_count, 2)
            self.assertEqual(rig["layers"]["nearGrip"], "closed")
            self.assertIn("nearGrip", draw.call_args.kwargs["messages"][-1]["content"])

    def test_actions(self):
        for text in ['向右走','走到长椅','小跑跨过水坑','走起来','dog running']:
            self.assertTrue(wants_stride(text))
        for text in ['在跑道挥手','停在走廊','不要走动','原地讲解']:
            self.assertFalse(wants_stride(text))

    def test_routing_before_planning(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with patch('studio.auto_stride.prepare',return_value=(
                    dict(kind='animal',stride=.3),dict(warnings=[]))) as bind, \
                 patch('studio.pipeline.prepare_local_asset',return_value=dict(
                    width=400,height=400,aspect=1,palette=[],matted_transparent=True,
                    subject_kind='animal',face_rig=None)) as asset, \
                 patch('studio.pipeline.plan_storyboard',side_effect=StopIteration) as plan:
                for mode in ('auto','cutout','stylized_rig'):
                    with self.assertRaises(StopIteration):
                        run_pipeline('向右跑',folder/'a.mp4',image_path=folder/'a.png',
                                     cloud_consent=True,image_mode=mode)
                    meta=plan.call_args.kwargs['image_meta']
                    self.assertEqual(meta.get('auto_stride'), 'animal' if mode=='auto' else None)
                bind.assert_called_once()
                self.assertFalse(asset.call_args_list[0].kwargs['face_tracking'])
