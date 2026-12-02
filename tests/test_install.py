import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from unlimited_motion import backend, install, runtime
from unlimited_motion.__main__ import main

SAMPLE = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><circle cx="16" cy="16" r="10"/></svg>'


class InstallTests(unittest.TestCase):
    def test_cold_install_without_gpu_stops_before_installing(self):
        with patch.object(install.metal, "gpu_available", return_value=False), \
             patch.object(runtime, "render_python") as bootstrap, patch.object(backend, "setup") as setup, \
             redirect_stderr(StringIO()) as err:
            self.assertEqual(main(["install", "--backend", "metal"]), 1)
            self.assertIn("cannot access a Metal GPU", err.getvalue())
            bootstrap.assert_not_called()
            setup.assert_not_called()

    def test_render_only_encodes_and_decodes_without_model(self):
        with patch.object(backend, "setup") as setup, redirect_stdout(StringIO()) as output:
            self.assertEqual(main(["install", "--render-only"]), 0)
            self.assertIn("Render verified", output.getvalue())
            setup.assert_not_called()

    def test_model_acceptance_requires_a_fresh_visible_result_on_requested_device(self):
        meta = {"cache_hit": False, "device": "metal-gpu"}
        with patch.object(backend, "trace", return_value=(SAMPLE, meta)) as trace:
            self.assertEqual(install.verify_model("metal"), meta)
            self.assertEqual(trace.call_args.args[1], "metal")
            self.assertTrue(trace.call_args.kwargs["fresh"])
            for invalid in ({"cache_hit": True}, {"cache_hit": False, "device": "cpu"}):
                trace.return_value = (SAMPLE, invalid)
                with self.assertRaisesRegex(RuntimeError, "fresh result"):
                    install.verify_model("metal")
            trace.return_value = (SAMPLE.replace(b'r="10"', b'r="0"'), meta)
            with self.assertRaisesRegex(RuntimeError, "empty drawing"):
                install.verify_model("metal")

    def test_cache_survives_new_checkouts_and_reuses_old_model_install(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"XDG_CACHE_HOME": tmp}):
            os.environ.pop("UNLIMITED_MOTION_HOME", None)
            checkout = Path(tmp) / "skill"
            with patch.object(backend, "ROOT", checkout):
                self.assertEqual(backend.model_home(), Path(tmp) / "unlimited-motion")
                (checkout / ".models/metal/weights").mkdir(parents=True)
                self.assertEqual(backend.model_home(), checkout / ".models")
                with patch.dict(os.environ, {"UNLIMITED_MOTION_HOME": str(Path(tmp) / "isolated")}):
                    self.assertEqual(backend.model_home(), (Path(tmp) / "isolated").resolve())

    def test_diagnostics_do_not_create_cache_in_empty_environment(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"UNLIMITED_MOTION_HOME": tmp}), \
             patch.object(runtime, "missing_render", return_value=["Pillow"]):
            runtime.render_python(["doctor"], inspect_only=True)
            self.assertEqual(list(Path(tmp).iterdir()), [])
