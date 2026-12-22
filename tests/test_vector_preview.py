import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen

from studio import web


class VectorPreviewTest(unittest.TestCase):
    def test_preview_appears_during_generation(self):
        job = dict(id="job-test", kind="generate", image_mode="unlimited_svg", status="running")
        with tempfile.TemporaryDirectory() as tmp, patch.object(web, "RUNS_ROOT", Path(tmp)), \
                patch.object(web, "_JOBS", {"job-test": job}), \
                web.ThreadingHTTPServer(("127.0.0.1", 0), web.StudioHandler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_port}"
            def current():
                with urlopen(base + "/api/jobs") as response:
                    return json.load(response)["jobs"][0]
            try:
                self.assertNotIn("vector_preview", current())
                path = Path(tmp) / "studio_jobs/job-test/assets/subject.unlimited.svg"
                path.parent.mkdir(parents=True)
                path.write_text('<svg xmlns="http://www.w3.org/2000/svg"><circle r="4"/></svg>')
                with urlopen(base + current()["vector_preview"]) as response:
                    self.assertEqual(response.read(), path.read_bytes())
                    self.assertIn("sandbox", response.headers["Content-Security-Policy"])
                job["status"] = "已删除"
                self.assertNotIn("vector_preview", current())
            finally:
                server.shutdown()
