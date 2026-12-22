import tempfile
import unittest
from pathlib import Path

from PIL import Image

from studio.assets import prepare_local_asset


class AssetExifTests(unittest.TestCase):
    def test_prepare_local_asset_transposes_exif_orientation_6(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "rotated.jpg"
            # Raw stored pixels: 200x100 (landscape), EXIF 6 = rotate 90 CW -> 100x200 (portrait)
            img = Image.new("RGB", (200, 100), (80, 140, 200))
            exif = img.getexif()
            exif[274] = 6
            img.save(src, format="JPEG", exif=exif.tobytes())

            info = prepare_local_asset(
                src,
                tmp_path / "out",
                auto_matte=False,
                subject_kind="object",
                face_tracking=False,
            )
            self.assertEqual((info["width"], info["height"]), (100, 200))
            self.assertLess(info["aspect"], 1.0)


if __name__ == "__main__":
    unittest.main()
