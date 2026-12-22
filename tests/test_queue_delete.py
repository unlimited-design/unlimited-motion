import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import web


class QueueDeletionTests(unittest.TestCase):
    def test_remove_preserves_output_and_other_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            film = folder / "film.mp4"
            film.write_bytes(b"keep")
            jobs = {"done": {"id": "done", "status": "ok", "out_mp4": str(film)},
                    "failed": {"id": "failed", "status": "failed"}}
            with patch.object(web, "_JOBS", jobs), patch.object(web, "_JOBS_FILE", folder / "jobs.json"):
                web._delete_queue_entry("done")
                self.assertEqual(json.loads(web._JOBS_FILE.read_text()), [jobs["failed"]])
                self.assertEqual(film.read_bytes(), b"keep")
                with self.assertRaises(ValueError):
                    web._delete_queue_entry("missing")

    def test_removed_worker_does_not_reappear(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(web, "RUNS_ROOT", Path(tmp)), \
                patch.object(web, "_JOBS", {}), patch.object(web, "_JOBS_FILE", Path(tmp) / "jobs.json"), \
                patch.object(web.threading, "Thread") as thread, \
                patch("studio.local_model.prerequisites", return_value=[]), \
                patch("studio.svg_task.run", side_effect=ValueError("test")):
            job = web._start_svg_job(dict(image_name="a.svg", image_b64="test", topic="test", duration=3, planner="local"))
            web._delete_queue_entry(job["id"])
            thread.call_args.kwargs["target"]()
            self.assertFalse(web._JOBS)
            self.assertEqual(json.loads(web._JOBS_FILE.read_text()), [])
