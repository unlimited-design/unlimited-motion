import tempfile
from pathlib import Path
import unittest
from PIL import Image, ImageDraw
from motion.seated import bind_seated, seated_profile


class SeatedTests(unittest.TestCase):
    def test_upright_jump_only(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            mask = Image.new('L', (180, 260))
            draw = ImageDraw.Draw(mask)
            draw.ellipse((10, 10, 170, 125), fill=255)
            draw.ellipse((16, 98, 168, 270), fill=255)
            mask.save(base/'matte.png')
            mask.convert('RGB').save(base/'reference.png')
            self.assertFalse(seated_profile(base, 'human', '跳'))
            self.assertFalse(seated_profile(base, 'animal', '向右走'))
            self.assertFalse(bind_seated(base, {'score':[{'lift':0}]}, 'animal', '跳'))
            spec = {'score':[{'lift':25}]}
            self.assertTrue(bind_seated(base, spec, 'animal', '小跳'))
            self.assertIn('seated_profile',spec)
            self.assertEqual(spec['score'],[{'lift':25}])
            mask.transpose(Image.Transpose.ROTATE_90).save(base/'matte.png')
            self.assertFalse(seated_profile(base, 'animal', '跳'))
