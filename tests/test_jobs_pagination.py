"""HTTP tests for the paged Studio queue and the existing bulk lookup contract."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

from studio import web


class JobsPaginationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.jobs = {f"job-{i}": {"id": f"job-{i}", "status": "ok"} for i in range(23)}
        cfg = patch.multiple(web, _JOBS=self.jobs, RUNS_ROOT=Path(tmp.name))
        cfg.start()
        self.addCleanup(cfg.stop)
        server = web.ThreadingHTTPServer(("127.0.0.1", 0), web.StudioHandler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_port}/api/jobs"

    def fetch(self, query=""):
        with urlopen(self.url + query, timeout=3) as response:
            return json.load(response)

    def test_only_requested_rows_touch_disk_and_receive_timing(self):
        with patch.object(web, "_visible_video", wraps=web._visible_video) as videos, \
                patch.object(web, "_enrich_job_timing", wraps=web._enrich_job_timing) as timing, \
                patch.object(web, "_vector_preview", wraps=web._vector_preview) as preview:
            result = self.fetch("?page=2&page_size=5")
            self.assertEqual([j["id"] for j in result["jobs"]], [f"job-{i}" for i in range(17, 12, -1)])
            self.assertEqual([result[k] for k in ("page", "page_size", "total", "pages")], [2, 5, 23, 5])
            self.assertNotIn("illustrate_svg", result)
            self.assertEqual([fn.call_count for fn in (videos, timing, preview)], [5, 5, 5])
            self.assertEqual(result["jobs"][0]["progress_pct"], 100)
            self.assertNotIn("progress_pct", self.jobs["job-17"])

    def test_out_of_range_after_delete_and_empty(self):
        last = self.fetch("?page=99")
        self.assertEqual((last["page"], len(last["jobs"])), (3, 3))
        for i in range(3):
            self.jobs.pop(f"job-{i}")
        self.assertEqual(self.fetch("?page=3")["page"], 2)
        self.jobs.clear()
        empty = self.fetch("?page=2")
        self.assertEqual((empty["page"], empty["pages"], empty["total"], empty["jobs"]), (1, 1, 0, []))

    def test_focus_and_known_ids(self):
        self.assertEqual(self.fetch("?page=3&focus_id=job-22")["page"], 1)
        self.assertEqual(self.fetch("?page=1&focus_id=job-2")["page"], 3)
        self.assertEqual(self.fetch("?page=2&focus_id=missing")["page"], 2)
        self.assertEqual(self.fetch("?ids=")["jobs"], [])
        selected = self.fetch("?ids=job-1%2Cjob-22%2Cmissing%2Cjob-1")
        self.assertEqual([j["id"] for j in selected["jobs"]], ["job-1", "job-22"])

    def test_reject_invalid_parameters(self):
        for query in ("page=0", "page=-1", "page=x", "page=1&page=2", "page_size=", "page_size=101",
                      "ids=a&page=1", "ids=" + ",".join(map(str, range(101)))):
            with self.subTest(query=query), self.assertRaises(HTTPError) as error:
                self.fetch("?" + query)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()

    def test_legacy_list_stays_complete(self):
        data = self.fetch()
        self.assertEqual(set(data), {"jobs"})
        self.assertEqual([j["id"] for j in data["jobs"]], list(reversed(self.jobs)))
