"""Verify public HTTP and renderer boundaries without external requests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from motion import settings, svg_motion_ai
from studio import svg_task, web


class PublicReleaseTests(unittest.TestCase):
    def test_disconnected_browser_closes_only_its_connection(self):
        handler = object.__new__(web.StudioHandler)
        for error in (ConnectionResetError, BrokenPipeError):
            handler.close_connection = False
            with patch.object(web.BaseHTTPRequestHandler, "handle_one_request", side_effect=error):
                handler.handle_one_request()
            self.assertTrue(handler.close_connection)
        with patch.object(web.BaseHTTPRequestHandler, "handle_one_request", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                handler.handle_one_request()

    def test_unknown_input_services_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "引擎"):
            svg_motion_ai.image_to_svg_tiled(Path("not-sent"), engine="unknown")
        with self.assertRaises(ValueError):
            svg_task.preflight(dict(image_name="a.png", topic="demo", duration=3,
                                    stylize=True, illustration_model="other"))

    def test_child_environment_is_an_allowlist(self):
        with patch.dict("os.environ", {"PATH": "tool", "OTHER_ACCOUNT_TOKEN":"hidden",
                                       "OPENROUTER_API_KEY":"hidden", "NODE_OPTIONS":"hidden"}, clear=True):
            self.assertEqual(settings.render_env(), {"PATH": "tool"})

    def test_public_job_and_error(self):
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-private"}):
            row = web._public_job(dict(id="job-a", out_mp4="/tmp/a", image_name="private",
                                  error=f"test-private {web.RUNS_ROOT}/a\nprivate detail"))
            self.assertEqual(row, {"id": "job-a", "error": "[redacted] [local]/a"})

    def test_only_completed_output_is_visible(self):
        with TemporaryDirectory() as tmp, patch.object(web, "RUNS_ROOT", Path(tmp).resolve()):
            folder = web.RUNS_ROOT / "studio_jobs/job-demo"
            folder.mkdir(parents=True)
            (folder / "film.mp4").write_bytes(b"video")
            handler = object.__new__(web.StudioHandler)
            handler.headers = {"Host": "localhost:8765"}
            with patch.object(handler, "send_error") as denied, patch.object(handler, "_serve_file_with_range") as send:
                for name in ("input.jpg", "timeline.json", "film.mp4", "../job-demo/film.mp4"):
                    handler.path = "/media/studio_jobs/job-demo/" + name
                    handler.do_GET()
                    self.assertEqual(denied.call_args.args[0], 403)
                send.assert_not_called()
                (folder / "evidence.json").write_text("{}")
                handler.path = "/media/studio_jobs/job-demo/film.mp4"
                handler.do_GET()
                send.assert_called_once_with(folder / "film.mp4")
                self.assertEqual(web._scan_runs()[0]["run_dir"], "studio_jobs/job-demo")
            handler.path = "/api/svg-capabilities"
            with patch.object(handler, "send_error") as denied:
                handler.do_GET()
                self.assertEqual(denied.call_args.args[0], 404)
