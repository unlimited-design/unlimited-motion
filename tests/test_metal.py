import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unlimited_motion import backend, metal
from unlimited_motion.io import ROOT, read_json, write_json
from unlimited_motion.workflow import prepare, finish


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


class MetalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name).resolve()

    def test_apple_silicon_defaults_to_metal_and_preserves_explicit_legacy(self):
        with patch("platform.system", return_value="Darwin"), patch("platform.machine", return_value="arm64"):
            self.assertEqual(backend.native(), "metal")
        self.assertIn("mlx", backend.MODELS)

    def test_resume_and_reject_wrong_range_without_appending(self):
        dest = self.home / "weight.part"
        dest.write_bytes(b"abcd")
        with patch.object(metal, "urlopen", return_value=Response(b"abc", 206, {"Content-Range": "bytes 0-2/7"})):
            with self.assertRaisesRegex(ValueError, "Unexpected Content-Range"):
                metal.receive_weight("https://example.invalid/weight", dest, 7)
        self.assertEqual(dest.read_bytes(), b"abcd")
        with patch.object(metal, "urlopen", return_value=Response(b"efg", 206, {"Content-Range": "bytes 4-6/7"})) as get:
            metal.receive_weight("https://example.invalid/weight", dest, 7)
        self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=4-6")
        self.assertEqual(dest.read_bytes(), b"abcdefg")

    def test_server_ignoring_range_restarts_full_file(self):
        dest = self.home / "weight.part"
        dest.write_bytes(b"stale")
        with patch.object(metal, "urlopen", return_value=Response(b"correct", 200, {"Content-Length": "7"})):
            metal.receive_weight("https://example.invalid/weight", dest, 7)
        self.assertEqual(dest.read_bytes(), b"correct")

    def test_hash_mismatch_is_never_published_and_mirror_recovers(self):
        payload = b"right"
        other = b"wrong"
        responses = [Response(b, 200, {}) for b in (other, other, payload)]
        with patch.object(metal, "urlopen", side_effect=responses), patch.object(metal.time, "sleep"):
            metal.fetch_file(self.home, "config.json", hashlib.sha256(payload).hexdigest())
        self.assertEqual((self.home/"config.json").read_bytes(), payload)
        self.assertFalse((self.home/"config.json.part").exists())

    def test_borrowed_checkpoint_validation_and_stale_install(self):
        src = self.home / "borrowed"
        src.mkdir()
        file = src / "weight"
        file.write_bytes(b"abcd")
        env = self.home / "venv/bin/python"
        env.parent.mkdir(parents=True)
        env.touch()
        with patch.object(metal, "gpu_available", return_value=True), \
             patch.object(metal, "runtime") as runtime, \
             patch.object(metal, "manifest", return_value={"weight": hashlib.sha256(b"abcd").hexdigest()}):
            metal.install(self.home, src)
            runtime.assert_called_once()
            self.assertTrue(metal.ready(self.home))
            file.write_bytes(b"changed")
            self.assertFalse(metal.ready(self.home))
            with self.assertRaisesRegex(ValueError, "mismatched"):
                metal.install(self.home, src)

    def test_subprocess_contract_cache_and_failed_fresh_run(self):
        im = self.home / "reference.png"
        im.write_bytes(b"input")
        weights = self.home / "weights"
        weights.mkdir()
        write_json(self.home / "ready.json", {"backend": "metal", "repo": "baidu/Unlimited-SVG",
                   "revision": metal.REVISION, "precision": "bf16", "engine": "unlimited-svg-mlx==0.1.0",
                   "weights": str(weights), "lock_sha256": "test"})
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><circle r="5"/></svg>'
        def run(cmd, **kwargs):
            py, wrapper, checkpoint, square, out, metrics = cmd
            self.assertEqual(Path(py), self.home / "venv/bin/python")
            self.assertEqual(Path(wrapper).name, "infer_metal.py")
            self.assertEqual((Path(checkpoint), Path(square)), (weights, im))
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            Path(out).write_bytes(svg)
            Path(metrics).write_text(json.dumps({"device":"metal-gpu","generation_seconds":1.25}))
        with patch.object(backend, "setup", return_value=self.home), patch.object(backend.subprocess, "run", side_effect=run) as child:
            data, info = backend.trace(im, "metal", fresh=True)
            self.assertEqual(svg, data)
            self.assertFalse(info["cache_hit"])
            self.assertEqual(info["generation_seconds"], 1.25)
            self.assertEqual(info["svg_sha256"], hashlib.sha256(svg).hexdigest())
            _, hit = backend.trace(im, "metal")
            self.assertTrue(hit["cache_hit"])
            self.assertNotIn("generation_seconds", hit)
            child.assert_called_once()
            child.side_effect = RuntimeError("Metal unavailable")
            with self.assertRaisesRegex(RuntimeError, "Metal unavailable"):
                backend.trace(im, "metal", fresh=True)
            self.assertEqual(backend.trace(im, "metal")[0], svg)

    def test_bundled_acceptance_take_can_render_from_the_raster_entry(self):
        sample = ROOT / "examples/metal-buoy"
        # Substitutes only the GPU in CI. Run-Metal.command requires real output on a Mac.
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80"><circle cx="40" cy="40" r="28"/></svg>'
        with patch.object(backend, "trace", return_value=(svg, {"cache_hit": False})) as trace:
            job = prepare(self.home / "buoy", "object", image=sample / "buoy.png",
                          take=sample / "take.json", engine="metal", fresh=True)
        self.assertTrue(trace.call_args.kwargs["fresh"])
        self.assertTrue(finish(job, auto=True).is_file())
        self.assertEqual(read_json(job / "state.json")["film"]["frames"], 48)
