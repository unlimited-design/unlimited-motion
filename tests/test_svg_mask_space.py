from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image, ImageDraw
from studio.svg_task import _convert
from motion.actor import bound_image
from motion.svg_cleanup import _strip_backdrop_and_tighten_viewbox
from motion.io import viewbox, svg_tree


class MaskSpaceTests(TestCase):
    def test_tight_human_svg_keeps_its_own_bounds(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "input.png"
            image = Image.new("RGBA", (200, 200))
            ImageDraw.Draw(image).rectangle((60, 10, 139, 189), fill="navy")
            image.save(src)
            svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><rect x="60" y="10" width="80" height="180" fill="navy"/></svg>'
            with patch('studio.svg_task._trace_single', return_value=(svg, {})):
                result, _ = _convert(src, root, dict(engine="qianfan",kind="human",remove_bg=False))
            clean, _ = _strip_backdrop_and_tighten_viewbox(result)
            matte = root / "matte.png"
            _, _, w, h = viewbox(svg_tree(clean))
            _, (width, height), mask = bound_image(clean, 600, matte if matte.exists() else None)
            self.assertAlmostEqual(width/height, w/h, delta=.002)
            self.assertIsNone(mask)
            self.assertTrue((root / 'reference-matte.png').exists())
            with patch('studio.svg_task._trace_single', return_value=(svg, {})):
                _convert(src, root, dict(engine="qianfan",kind="animal",remove_bg=False))
            self.assertTrue(matte.exists())
