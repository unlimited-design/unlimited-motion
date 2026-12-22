import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from PIL import Image, ImageDraw

from studio.svg_task import validate, _convert
from motion.svg_motion_ai import summarize_svg_for_director


class SvgTaskTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", dict(OPENROUTER_API_KEY="test", QIANFAN_API_KEY="test"))
        env.start()
        self.addCleanup(env.stop)
        self.body = dict(image_name="a.png", image_b64="abc", topic="摇摆", duration=10,
                         approved_services=["svg-director", "svg-vector", "svg-qianfan", "svg-seedream"])

    def test_motion_drivers(self):
        body = dict(self.body, image_name="a.svg", cloud_consent=True)
        self.assertEqual(validate(body)["driver"], "gpt")
        for driver in ("rig", "both"):
            self.assertEqual(validate(dict(body, driver=driver))["driver"], driver)
            with self.assertRaises(ValueError):
                validate(dict(body, driver=driver, kind="multi-object"))
        with self.assertRaises(ValueError):
            validate(dict(body, driver="unknown"))

    def test_illustration_choice(self):
        body = dict(self.body, stylize=True, cloud_consent=True)
        for model in ("seedream-4.5",):
            self.assertEqual(validate(dict(body, illustration_model=model))["illustration_model"], model)
        with self.assertRaises(ValueError):
            validate(dict(body, illustration_model="auto"))

    def test_default_engine(self):
        with self.assertRaisesRegex(ValueError, "授权"):
            validate(self.body)
        self.assertEqual(validate(dict(self.body, cloud_consent=True))["engine"], "qianfan")

    def test_consent(self):
        for choice in (dict(engine="gpt-6.3"), dict(engine="qianfan"), dict(stylize=True, engine="qianfan")):
            with self.assertRaises(ValueError):
                validate({**self.body, **choice})
            validate({**self.body, **choice, "cloud_consent": True})

    def test_import(self):
        cfg = validate(dict(self.body, image_name="a.SVG", engine="qianfan", stylize=True, cloud_consent=True))
        self.assertEqual(cfg["engine"], "import")
        self.assertFalse(cfg["stylize"])

    def test_limits(self):
        for choice in (dict(duration=16), dict(duration=0), dict(aspect="1:2"), dict(audio="x")):
            with self.assertRaises(ValueError):
                validate({**self.body, **choice})

    def test_unsupported_engine_and_cloud_approval(self):
        for engine in ("vector", "unlimited-svg-gguf"):
            with self.assertRaises(ValueError):
                validate(dict(self.body, engine=engine, cloud_consent=True))
        with self.assertRaisesRegex(ValueError, "授权"):
            validate(dict(self.body, image_name="a.svg", driver="rig"))

    def test_multi_object_sheet_preserves_positions(self):
        from motion.svg_motion_ai import stitch_tiles
        tile = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 50"><circle cx="25" cy="25" r="20" fill="#ee6655"/></svg>'
        from motion.sheet_masks import split_sheet

        sheet = Image.new("RGB", (130, 130), "white")
        draw = ImageDraw.Draw(sheet)
        for x, y in [(0, 0), (80, 0), (0, 80)]:
            draw.ellipse((x+5, y+5, x+45, y+45), fill="#ee6655")
        seam = [(0, 65), (129, 65)]
        boxes, _ = split_sheet(sheet, {"width": 130, "rows": [seam], "cuts": [[seam], []]}, 3)
        tiles = [(index, box, tile) for index, box in reversed(list(enumerate(boxes)))]
        data = stitch_tiles(tiles, 130, 130, per_object=True)
        layers = summarize_svg_for_director(data)["layers"]
        self.assertEqual(len(layers), 3)
        self.assertEqual(len({layer["id"] for layer in layers}), 3)
        self.assertLess(layers[0]["bbox"][2], layers[1]["bbox"][0])
        self.assertLess(layers[0]["bbox"][3], layers[2]["bbox"][1])
        with self.assertRaises(ValueError):
            stitch_tiles([], 130, 130, per_object=True)


class UploadTests(unittest.TestCase):
    def test_multi_picture_jpeg(self):
        from studio.svg_task import _check_raster
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'input.jpg'
            exif = Image.Exif()
            exif[274] = 6
            Image.new('RGB', (60, 40), 'red').save(
                src, 'MPO', save_all=True, exif=exif,
                append_images=[Image.new('RGB', (60, 40), 'blue')])
            original = src.read_bytes()
            with Image.open(_check_raster(src)) as primary:
                self.assertEqual(primary.format, "JPEG")
                self.assertEqual(primary.size, (40, 60))
                self.assertGreater(primary.getpixel((5,5))[0], 220)
                self.assertFalse(primary.getexif())
            self.assertEqual(original, src.read_bytes())

    def test_misnamed_format(self):
        from studio.svg_task import _check_raster
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'input.jpg'
            Image.new('RGB', (32, 32)).save(src, 'GIF')
            with self.assertRaisesRegex(ValueError, 'GIF'):
                _check_raster(src)


class QianfanRetryTests(unittest.TestCase):
    def test_incomplete_response_retries_same_engine(self):
        from unittest.mock import patch
        from studio.svg_task import _trace_single
        with tempfile.TemporaryDirectory() as td, patch("motion.api.Config.for_qianfan"), patch("motion.backend.trace") as trace:
            src = Path(td) / "reference.png"
            Image.new("RGB", (2048, 2048)).save(src)
            incomplete = ValueError("API model did not return a complete self-contained SVG")
            trace.side_effect = [incomplete, (b"<svg></svg>", {})]
            _, meta = _trace_single(src, lambda _: None)
            self.assertEqual(meta["reference_attempts"], ["reference.png", "retry-768.png"])
            self.assertEqual([c.args[1] for c in trace.call_args_list], ["qianfan"]*2)
            with Image.open(src) as original, Image.open(src.with_name("retry-768.png")) as retry:
                self.assertEqual((original.width, retry.width), (2048, 768))
            trace.reset_mock()
            trace.side_effect = incomplete
            with self.assertRaisesRegex(ValueError, "三次"):
                _trace_single(src, lambda _: None)
            self.assertEqual(trace.call_count, 3)
            trace.reset_mock()
            trace.side_effect = ValueError("invalid credentials")
            with self.assertRaisesRegex(ValueError, "credentials"):
                _trace_single(src, lambda _: None)
            self.assertEqual(trace.call_count, 1)


class DetailTests(unittest.TestCase):
    def test_bind_facial_strokes_without_altering_plan(self):
        from motion.svg_motion_ai import _attach_animal_details
        svg = b'<svg viewBox="0 0 100 100"><g id="head"/><g id="whiskers"/><g id="fur-details"><path d="M10 10L20 20"/><path d="M30 70L40 80"/></g></svg>'
        plan = {"part_rig":{"slots":{"head_part":["head"]},"pivots":{"head":[50,50]}}}
        data, bound = _attach_animal_details(svg, plan)
        self.assertEqual(plan["part_rig"]["slots"]["head_part"], ["head"])
        self.assertEqual(bound["part_rig"]["slots"]["head_part"], ["head","whiskers","bound-fur-0-0"])
        self.assertEqual(bound["part_rig"]["slots"]["torso"], ["bound-fur-0-1"])
        self.assertIn(b'bound-fur-0-0', data)
        self.assertIn(b'bound-fur-0-1', data)

    def test_blink_excludes_muzzle(self):
        from motion.svg_motion_ai import _attach_animal_details
        import xml.etree.ElementTree as ET
        svg = (b'<svg viewBox="0 0 100 100"><g id="head"/><g id="whiskers"/><g id="eyes">'
               b'<path d="M10 20L30 40"/><ellipse/><ellipse/>'
               b'<path d="M60 30L80 50"/><ellipse/><ellipse/>'
               b'<path id="mouth" d="M40 60L50 70"/></g></svg>')
        plan = {"part_rig":{"slots":{"head_part":["head"],"eyes":["eyes"]},"pivots":{"head":[50,50]}}}
        data, bound = _attach_animal_details(svg, plan)
        self.assertEqual(bound["part_rig"]["blink_centers"], {"blink-left":[20,30],"blink-right":[70,40]})
        self.assertIsNotNone(ET.fromstring(data).find("./g[@id='eyes']/path[@id='mouth']"))
        self.assertEqual(bound["part_rig"]["slots"]["eyes"], [])
