import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from studio import pipeline, unlimited_svg
from motion.svg_motion_ai import raster


class MatteVector(unittest.TestCase):
    def test_matte_first(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace).resolve()
            source, matte = root / 'original.jpg', root / 'subject.png'
            Image.new('RGB', (80, 60)).save(source)
            with patch.object(pipeline, 'illustrate_subject_with_seedream',
                              return_value=({'path': str(matte)}, [])), \
                 patch.object(pipeline, 'trace_image_to_svg', side_effect=InterruptedError) as trace:
                with self.assertRaises(InterruptedError):
                    pipeline.run_pipeline("test", root / 'film.mp4', image_path=source,
                                          image_mode="illustrate_svg", cloud_consent=True)
                trace.assert_called_once_with(matte, root / 'assets', name='subject', preserve_alpha=True)

    def test_background_and_hole(self):
        svg = unlimited_svg.parse_svg_asset('<svg viewBox="0 0 100 100"><rect width="100" height="100" fill="red"/></svg>')
        image = Image.new('RGBA', (100, 100))
        draw = ImageDraw.Draw(image)
        draw.ellipse((10, 10, 90, 90), fill='white')
        draw.ellipse((40, 40, 60, 60), fill=(0, 0, 0, 0))
        clipped = unlimited_svg._clip_to_subject(svg, image)
        alpha = raster(clipped['raw_svg'].encode(), 100, 100).getchannel('A')
        self.assertEqual([alpha.getpixel(pt) for pt in [(0, 0), (50, 25), (50, 50)]], [0, 255, 0])
        with self.assertRaises(ValueError):
            unlimited_svg._clip_to_subject(svg, Image.new('RGBA', (20, 20), 'white'))

    def test_rotation_before_trace(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            src = root / 'portrait.jpg'
            exif = Image.Exif()
            exif[274] = 6
            Image.new('RGB', (80, 60)).save(src, exif=exif)
            with patch.object(unlimited_svg, 'require_qianfan_key', return_value='test'), \
                 patch.object(unlimited_svg.requests, 'post', side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    unlimited_svg.trace_image_to_svg(src, root)
            with Image.open(root / 'subject.for_usvg.png') as prepared:
                self.assertEqual(prepared.size, (60, 80))

    def test_gradient_layer_collision(self):
        svg = unlimited_svg.parse_svg_asset(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
            '<defs><linearGradient id="tail"><stop stop-color="#333"/></linearGradient></defs>'
            '<g id="tail"><circle cx="50" cy="50" r="30" fill="url(#tail)"/></g></svg>')
        mask = Image.new('RGBA', (100, 100))
        ImageDraw.Draw(mask).ellipse((20, 20, 80, 80), fill='white')
        out = unlimited_svg._clip_to_subject(svg, mask)
        self.assertEqual(out['raw_svg'].count('id="usvg_tail"'), 1)
        self.assertEqual(raster(out['raw_svg'].encode(), 100, 100).getpixel((50, 50))[3], 255)
