import json
import unittest
from unittest.mock import MagicMock, patch

from studio import llm


class TimingTests(unittest.TestCase):
    @patch.object(llm, "require_model_key", return_value="mock")
    @patch.object(llm.time, "sleep")
    @patch.object(llm.requests, "post")
    def test_retry_and_first_text(self, post, sleep, key):
        busy, stream = MagicMock(), MagicMock()
        post.side_effect = [busy, stream]
        busy.__enter__.return_value.status_code = 503
        response = stream.__enter__.return_value
        response.status_code = 200
        response.headers = {"Content-Type": "text/event-stream"}
        response.iter_lines.return_value = [
            ": keepalive",
            "data: " + json.dumps({"model": llm.MODEL_ID, "choices": [
                {"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
            "data: [DONE]",
        ]
        with patch.object(llm.time, "monotonic", side_effect=[0, 5, 8]):
            text, meta = llm.chat_complete(stage="test", messages=[])
        self.assertEqual(text, "ok")
        self.assertEqual(meta["retries"], ["503"])
        self.assertEqual(meta["first_content_s"], 5)
        self.assertEqual(meta["elapsed_s"], 8)

    @patch("motion.rgba_pipeline.matte_subject_birefnet")
    def test_local_matte(self, matte):
        from PIL import Image
        from studio.assets import _matte_local
        im = Image.new("RGBA", (40,40), "red")
        matte.return_value = (im, {"backend":"local"})
        self.assertTrue(_matte_local(im)[1])
        matte.assert_called_once()
        matte.side_effect = RuntimeError("weights")
        with self.assertRaisesRegex(RuntimeError, "weights"):
            _matte_local(im)
