"""Check both Studio launch commands and the public browser routes."""
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

from studio import web


class StudioNavigationTests(unittest.TestCase):
    def test_studio_entrypoint(self):
        with patch.object(web, "serve", return_value=0) as serve:
            self.assertEqual(web.main([]), 0)
            serve.assert_called_once_with("127.0.0.1", 8765)
            serve.reset_mock()
            self.assertEqual(web.main(["--port", "18765"]), 0)
            serve.assert_called_once_with("127.0.0.1", 18765)

    def test_studio_is_local_only(self):
        with self.assertRaisesRegex(ValueError, "本机"):
            web.serve("0.0.0.0", 0)

    def test_public_pages(self):
        with web.ThreadingHTTPServer(("127.0.0.1", 0), web.StudioHandler) as server:
            base = f"http://127.0.0.1:{server.server_port}"
            threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
            try:
                for path in ("/", "/index.html", "/create", "/library", "/rig"):
                    with self.subTest(path=path), urlopen(base + path, timeout=3) as response:
                        page = response.read().decode()
                        self.assertIn("<h1>Open Motion Studio</h1>", page)
                        for name in ("create", "library", "rig"):
                            self.assertIn(f'id="view-{name}"', page)
                        for removed in ("video40", "view-tech", "syncTechPlayer", "技术方案", "40 题测试集"):
                            self.assertNotIn(removed, page)
                for path in ("/video40", "/tech", "/assets/studio.html", "/batch", "/api/batch"):
                    with self.subTest(path=path), self.assertRaises(HTTPError) as error:
                        urlopen(base + path, timeout=3)
                    self.assertEqual(error.exception.code, 404)
                    error.exception.close()
            finally:
                server.shutdown()
