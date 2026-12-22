"""Local routing and Chromium trajectory regression tests. No model or image uploads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from studio import pipeline, web
from studio.diagram import diagram_candidate, diagram_layout, validate_tracks
from studio.planner import plan_storyboard
from studio.codegen import build_shot_codegen_prompt


class DiagramTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / 'test.png'
        self.img = Image.new('RGB', (400, 200), 'white')
        self.img.paste('red', (40, 20, 80, 80))
        self.img.paste('red', (240, 100, 280, 160))
        self.img.save(self.path)
        self.topic = '两个物体依次向左移动'

    def test_uncropped_separate_same_color(self):
        layout = diagram_layout(self.path)
        self.assertEqual(layout['aspect'], 2)
        self.assertEqual([r['box'] for r in layout['regions']],
                         [[100, 100, 200, 400], [600, 500, 700, 800]])
        self.assertFalse(diagram_candidate('让图里的狗跳过两个纸箱'))
        self.assertFalse(diagram_candidate('让照片里的两艘船先后开走'))
        self.assertFalse(diagram_candidate('让两个图标随风飘'))
        self.assertTrue(diagram_candidate(self.topic))

    def test_ambiguous_or_transparent_not_flat(self):
        for other in (Image.new('RGB', (64, 64), 'red'), Image.new('RGBA', (64, 64)),
                      Image.effect_noise((96, 96), 40)):
            other.save(self.path)
            self.assertIsNone(diagram_layout(self.path))
            with self.assertRaisesRegex(ValueError, '色块'):
                pipeline.run_pipeline(self.topic, self.root/'a.mp4', image_path=self.path,
                                      image_mode='diagram')

    @patch('studio.pipeline.prepare_local_asset', side_effect=AssertionError)
    @patch('studio.pipeline.plan_storyboard', side_effect=StopIteration)
    def test_no_matte_or_cloud_image(self, planner, asset):
        for mode in ('auto', 'diagram'):
            with self.assertRaises(StopIteration):
                pipeline.run_pipeline(self.topic, self.root/'a.mp4', image_path=self.path,
                                      image_mode=mode, cloud_consent=mode == 'auto')
            self.assertEqual(planner.call_args.kwargs['image_mode'], 'diagram')
            self.assertEqual(planner.call_args.kwargs['image_meta'], diagram_layout(self.path))
        with self.assertRaisesRegex(ValueError, '授权'):
            pipeline.run_pipeline(self.topic, self.root/'a.mp4', image_path=self.path)
        with self.assertRaises(AssertionError):
            pipeline.run_pipeline(self.topic, self.root/'a.mp4', image_path=self.path,
                                  cloud_consent=True, image_mode='cutout')
        asset.assert_called_once()
        with self.assertRaisesRegex(ValueError, '示意图'):
            web._start_generate_job({'topic': self.topic, 'image_mode': 'diagram'})

    def test_planner_and_codegen_receive_geometry_not_pixels(self):
        shot = dict(id="s1", narration="两块先后移动", anchor_words=["先后"],
                    visual_brief="移动", tracks={"a": "move", "b": "move"},
                    contacts=[["a", "b"]], use_input_image=True)
        data = dict(title="移动", theme=dict(bg="#fff", text="#000"), shots=[shot])
        with patch('studio.planner.chat_json', return_value=(data, {})) as model:
            plan, _ = plan_storyboard(self.topic, has_image=True, image_mode='diagram',
                                      image_meta=diagram_layout(self.path))
        self.assertFalse(shot['use_input_image'])
        prompt = build_shot_codegen_prompt(plan=plan, shot=shot, shot_index=0, total_shots=1,
                                           duration=2, anchors={}, safe_area={}, assets_summary={})
        self.assertIn('data-track', prompt[1]['content'])
        for messages in (model.call_args.kwargs['messages'], prompt):
            text = json.dumps(messages, ensure_ascii=False)
            self.assertIn(self.topic, text)
            self.assertIn('#ff0000', text)
            self.assertNotIn('base64', text)
            self.assertNotIn(str(self.path), text)
        for bad in ({'tracks': {}}, {'tracks': {'a': 'bounce'}}, {'contacts': [['a', 'z']]},
                    {'contacts': [['b', 'b']]}, {'contacts': [None]}):
            with self.assertRaises(ValueError):
                validate_tracks({**shot, **bad})

    def test_resume_checks_layout_before_any_remote_inference(self):
        plan = {"diagram": {"request": self.topic, "layout": diagram_layout(self.path)}}
        (self.root/'storyboard.json').write_text(json.dumps(plan))
        Image.new('RGB', (128, 128), 'grey').save(self.path)
        with patch.object(pipeline, 'prepare_local_asset', side_effect=AssertionError), \
                self.assertRaisesRegex(ValueError, '布局不一致'):
            pipeline.run_pipeline(self.topic, self.root/'film.mp4', image_path=self.path,
                                  image_mode='auto', cloud_consent=True, resume=True)

    def test_stroke_edges_and_flat_paths(self):
        ctx = dict(duration=1, assets={}, anchors={}, theme={},
                   trackSpec={'roles': {'beam': 'fixed', 'ball': 'fixed'},
                              'contacts': [['beam', 'ball']]})
        code = '''function renderShot(t,ctx) {
          return `<svg viewBox="0 0 1280 720">
            <g data-track="beam" transform="scale(2)">
              <path d="M10 100 H200" stroke="red" stroke-width="4"/>
            </g>
            <circle data-track="ball" cx="150" cy="182" r="10" stroke="black" stroke-width="8"/>
          </svg>`;
        }'''
        result = pipeline.check_shot_l2(code, ctx)
        self.assertTrue(result['ok'], result['errors'])
        self.assertEqual(result['tracks']['contacts'][0]['minBoxGapPx'], 0)
        hidden = code.replace('stroke="red"', 'stroke="none"')
        self.assertFalse(pipeline.check_shot_l2(hidden, ctx)['ok'])

    def test_contact_must_survive_frame_sampling(self):
        ctx = dict(duration=1, fps=10, assets={}, theme={},
                   anchors={'hit': {'start': .35, 'end': .4}},
                   trackSpec={'roles': {'a': 'move', 'b': 'fixed'},
                              'contacts': [['a', 'b']]})
        code = '''function renderShot(t,ctx) {
          return `<svg viewBox="0 0 1280 720">
            <circle data-track="a" cx="${100-20*Math.abs(t-.35)}" cy="200" r="10"/>
            <circle data-track="b" cx="120" cy="200" r="10"/>
          </svg>`;
        }'''
        # Exactly touching at a word anchor between frames is invisible.
        missed = pipeline.check_shot_l2(code, ctx)
        self.assertFalse(missed['ok'])
        self.assertEqual(missed['tracks']['samples'], 10)
        self.assertEqual(missed['tracks']['contacts'][0]['minBoxGapPx'], 1)
        # A later shot begins off the frame grid. Local .35 is now global .4.
        aligned = pipeline.check_shot_l2(code, dict(ctx, shotStart=.05, lastShot=False))
        self.assertTrue(aligned['ok'], aligned['errors'])
        self.assertEqual(aligned['tracks']['contacts'][0]['at'], .35)

    def test_chromium_checks_real_svg_motion(self):
        ctx = dict(width=1280, height=720, duration=2, assets={}, anchors={}, theme={},
                   trackSpec={'roles': {'a': 'move', 'b': 'fixed', 'c': 'turn'},
                              'contacts': [['a', 'b']]})
        code = '''function renderShot(t,ctx) {
          return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720">
            <circle data-track="a" cx="${100+Math.min(80,50*t)}" cy="200" r="10"/>
            <rect data-track="b" x="190" y="190" width="24" height="20"/>
            <g data-track="c" transform="rotate(${t*40} 300 250)">
              <rect x="300" y="240" width="24" height="20"/></g></svg>`;
        }'''
        result = pipeline.check_shot_l2(code, ctx)
        self.assertTrue(result['ok'], result['errors'])
        self.assertGreater(result['tracks']['samples'], 20)
        self.assertGreater(result['tracks']['objects']['c']['turnDeg'], 70)
        bad = code.replace('50*t', '0').replace('t*40', '0').replace('x="190"', 'x="${190+t*8}"')
        result = pipeline.check_shot_l2(bad, ctx)
        self.assertFalse(result['ok'])
        for message in ('movement', 'fixed', 'rotate', 'contact'):
            self.assertIn(message, ' '.join(result['errors']))
        result = pipeline.check_shot_l2(code.replace('data-track="c"', 'data-track="a"'), ctx)
        self.assertIn('duplicate', ' '.join(result['errors']))
        self.assertIn('Missing', ' '.join(result['errors']))
