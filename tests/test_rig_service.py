from email.message import Message
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from studio import rig_service, web


class RigServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for name in ("runtime", "weights"):
            (self.home / name).mkdir()
        env = patch.dict(os.environ, MOTION_RIG_RUNTIME=str(self.home), EXAMPLE_TOKEN="private")
        env.start()
        self.addCleanup(env.stop)

    def test_default_runs_in_process(self):
        del os.environ["MOTION_RIG_RUNTIME"]
        with patch.object(rig_service, "_analyze", return_value={"kind": "human"}) as local:
            self.assertEqual(rig_service.analyze_upload(b"data"), {"kind": "human"})
            local.assert_called_once_with(b"data")

    @patch("studio.rig_service.subprocess.run")
    def test_isolated_worker(self, run):
        run.return_value.stdout = b'{"result":{"kind":"animal"}}'
        self.assertEqual(rig_service.analyze_upload(b"data"), {"kind": "animal"})
        opts = run.call_args.kwargs
        self.assertEqual(opts["input"], b"data")
        self.assertEqual(opts["env"]["PYTHONPATH"], str(self.home / "runtime"))
        self.assertNotIn("EXAMPLE_TOKEN", opts["env"])
        self.assertNotIn("MOTION_RIG_RUNTIME", opts["env"])
        self.assertEqual(run.call_args.args[0][-1], str(self.home))

    @patch("studio.rig_service.subprocess.run")
    def test_worker_errors_do_not_fall_back(self, run):
        run.return_value.stdout = b'{"error":"invalid image"}'
        with self.assertRaisesRegex(ValueError, "invalid image"):
            rig_service.analyze_upload(b"data")
        run.return_value.stdout = b'{"unavailable":"no weights"}'
        with self.assertRaisesRegex(rig_service.RigUnavailable, "no weights"):
            rig_service.analyze_upload(b"data")
        run.side_effect = subprocess.TimeoutExpired("worker", 120)
        with self.assertRaisesRegex(rig_service.RigUnavailable, "超时"):
            rig_service.analyze_upload(b"data")
        (self.home / "runtime").rmdir()
        with self.assertRaisesRegex(rig_service.RigUnavailable, "运行目录"):
            rig_service.analyze_upload(b"data")
        self.assertEqual(run.call_count, 3)

    @patch("studio.rig_service.shutil.which", return_value="/bin/ffmpeg")
    @patch("studio.auto_rig.analyze_upload")
    def test_missing_dependencies(self, analyze, ffmpeg):
        for error, message in [(ImportError(), "RTMLib"), (FileNotFoundError(), "模型")]:
            analyze.side_effect = error
            with self.assertRaisesRegex(rig_service.RigUnavailable, message):
                rig_service._analyze(b"data")
        ffmpeg.return_value = None
        with self.assertRaisesRegex(rig_service.RigUnavailable, "FFmpeg"):
            rig_service._analyze(b"data")

    @patch("studio.rig_service.analyze_upload")
    def test_local_http_errors_and_origin(self, analyze):
        headers = Message()
        headers["Content-Type"] = "application/octet-stream"
        headers["Content-Length"] = "1"
        headers["Host"] = "127.0.0.1"
        handler = Mock(path="/api/auto-rig", headers=headers, client_address=("127.0.0.1", 1234))
        web.StudioHandler.do_POST(handler)
        self.assertEqual(handler._send_json.call_args.kwargs["status"], 403)
        analyze.assert_not_called()
        headers["Origin"] = "http://127.0.0.1"
        for error, status in [(rig_service.RigUnavailable("missing"), 503), (ValueError("invalid"), 422)]:
            handler.rfile = io.BytesIO(b"x")
            analyze.side_effect = error
            web.StudioHandler.do_POST(handler)
            handler._send_json.assert_called_with({"error": str(error)}, status=status)
