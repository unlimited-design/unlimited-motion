import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from motion import api


class Response:
    def __init__(self, payload):
        self.payload = payload
        self.status = 200

    def read(self):
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ApiTests(unittest.TestCase):
    def test_extract_svg_from_fenced_response_and_validate(self):
        svg = api.extract_svg(
            "Here is the result:\n```svg\n"
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
            "<rect width=\"10\" height=\"10\"/></svg>\n```"
        )
        self.assertTrue(svg.startswith(b"<svg"))
        with self.assertRaises(ValueError):
            api.extract_svg("No SVG was generated")

    def test_qianfan_uses_dedicated_env_key_and_model_prompt(self):
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "generic"}, clear=True):
            with self.assertRaisesRegex(ValueError, "QIANFAN_API_KEY"):
                api.Config.for_qianfan()
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {
            "QIANFAN_API_KEY": "qianfan-secret",
        }):
            image = Path(tmp) / "reference.png"
            Image.new("RGB", (2, 2), "red").save(image)
            config = api.Config.for_qianfan(timeout=5)
            response = Response({"text": '<svg xmlns="http://www.w3.org/2000/svg"><rect width="2" height="2"/></svg>'})
            with patch.object(api.urllib.request, "build_opener") as opener:
                opener.return_value.open.return_value = response
                api.trace(image, config)
            request = opener.return_value.open.call_args.args[0]
            body = json.loads(request.data)
            self.assertEqual(request.full_url, "https://qianfan.baidubce.com/v2/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer qianfan-secret")
            self.assertEqual(opener.return_value.open.call_args.kwargs["timeout"], 5)
            self.assertEqual(body["model"], "unlimited-svg")
            content = body["messages"][0]["content"]
            self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(content[1], {"type": "text", "text": "<image> SVG:"})
            self.assertNotIn("qianfan-secret", repr(config))
            self.assertNotIn("qianfan-secret", repr(config.public_identity()))
