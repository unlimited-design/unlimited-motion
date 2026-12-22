import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import pipeline as p


def scene(x, expression="1"):
    return f'''function renderShot(t,ctx){{
        const value={expression};
        return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720">
        <rect width="1280" height="720" fill="#fff"/>
        <circle cx="50" cy="60" r="20"/>
        <text x="{x}" y="208" font-size="42">梧桐站</text></svg>`;
    }}'''


class SpeedTests(unittest.TestCase):
    ctx = dict(width=1280, height=720, duration=2, assets={}, anchors={}, theme={})

    def test_offstage_vs_clipped(self):
        far = p.check_shot_l2(scene(4218), self.ctx)
        self.assertTrue(far['ok'])
        self.assertTrue(far['warnings'])
        self.assertFalse(p.check_shot_l2(scene(1220), self.ctx)['ok'])

    def test_local_fix_reaudited(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, 'repair_shot_code') as remote:
            result = p._heal_existing_code(
                shot_id='shot_01', initial_code=scene(100, 'Math.exp(-t**2)'),
                initial_meta={}, ctx_template=self.ctx, cues=[], narration='', visual_brief='',
                shared_base_code=None, shots_dir=Path(tmp), max_repairs=0)
            self.assertEqual(result['qa_history'][0]['local_fix'], 'gaussian_exponent')
            self.assertTrue(result['qa_history'][0]['l2_ok'])
            remote.assert_not_called()
        self.assertEqual(p._fix_gaussian('x=-a**2'), 'x=-a**2')

    def test_slot_released_on_error(self):
        with patch.object(p, '_run_node_json', side_effect=[RuntimeError(), {}]):
            with self.assertRaises(RuntimeError):
                p._render_queued({}, None, lambda *_: None, 78)
            self.assertIn('queueSec', p._render_queued({}, None, lambda *_: None, 78))
