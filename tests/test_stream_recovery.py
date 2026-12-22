import json
import unittest
from unittest.mock import MagicMock, patch

from studio import llm


def event(text, finish=None, model=llm.MODEL_ID):
    return "data: " + json.dumps({"model": model, "choices": [
        {"delta": {"content": text}, "finish_reason": finish}]})


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.post = MagicMock()
        self.response = self.post.return_value.__enter__.return_value
        self.response.status_code = 200
        self.response.headers = {"Content-Type": "text/event-stream"}

    def call(self):
        with patch.object(llm, "require_model_key", return_value="mock"), \
             patch.object(llm.requests, "post", self.post), patch.object(llm.time, "sleep"):
            return llm.chat_complete(stage="test", messages=[])

    def test_partial_eof_restarts_on_same_route(self):
        self.response.iter_lines.side_effect = [
            [event("discard")], [event("fresh", "stop"), "data: [DONE]"]]
        text, meta = self.call()
        self.assertEqual(text, "fresh")
        self.assertEqual(meta["retries"], ["ChunkedEncodingError"])
        self.assertEqual(self.post.call_count, 2)
        self.assertEqual(self.post.call_args_list[0], self.post.call_args_list[1])

    def test_retry_budget(self):
        self.response.iter_lines.return_value = [event("partial")]
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            self.call()
        self.assertEqual(self.post.call_count, 3)

    def test_rejected_access_never_retries(self):
        self.response.status_code = 403
        self.response.text = "region restricted"
        with self.assertRaisesRegex(RuntimeError, "403"):
            self.call()
        self.assertEqual(self.post.call_count, 1)

    def test_wrong_model_before_eof_never_retries(self):
        self.response.iter_lines.return_value = [event("wrong", model="other")]
        with self.assertRaisesRegex(RuntimeError, "unexpected model"):
            self.call()
        self.assertEqual(self.post.call_count, 1)

    def test_explicit_truncation_never_retries(self):
        self.response.iter_lines.return_value = [event("partial", "length")]
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.call()
        self.assertEqual(self.post.call_count, 1)

    def test_real_socket_clean_eof(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread

        bodies = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                data = event("discard") if len(bodies) == 1 else (
                    event("fresh", "stop") + "\n\ndata: [DONE]")
                self.wfile.write((data + "\n\n").encode())

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            try:
                with patch.object(llm, "ENDPOINT", f"http://127.0.0.1:{server.server_port}"), \
                     patch.object(llm, "require_model_key", return_value="mock"), \
                     patch.dict(llm.os.environ, {"no_proxy": "127.0.0.1"}), \
                     patch.object(llm.time, "sleep"):
                    text, meta = llm.chat_complete(stage="test", messages=[])
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(text, "fresh")
        self.assertEqual(meta["retries"], ["ChunkedEncodingError"])
        self.assertEqual(len(bodies), 2)
        self.assertEqual(bodies[0], bodies[1])
