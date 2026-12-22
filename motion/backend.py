"""Cached SVG tracing for the Studio image pipeline."""
import hashlib
import subprocess
import tempfile
import threading
from pathlib import Path
import time

from . import api, runtime
from .io import ROOT, atomic, digest, svg_tree, read_json
from . import metal
from .settings import render_env

_METAL_LOCK = threading.Lock()


def trace(square, backend, fresh=False, api_config=None):
    if backend == "mlx-q8":
        with _METAL_LOCK:
            errors = metal.prerequisites()
            if errors:
                raise RuntimeError(errors[0])
            return trace_locked(Path(square), metal.directory(), fresh)
    if backend != "qianfan":
        raise ValueError("Unsupported SVG tracing engine")
    config = api_config or api.Config.for_qianfan()
    home = runtime.cache_home() / config.backend
    home.mkdir(parents=True, exist_ok=True)
    identity = config.public_identity()
    key = digest(
        Path(square).read_bytes(),
        identity["base_url"].encode("utf-8"),
        identity["model"].encode("utf-8"),
        b"api-svg-v1",
    )
    cached = home / "traces" / (key + ".svg")
    if cached.is_file() and not fresh:
        data = cached.read_bytes()
        svg_tree(data)
        return data, dict(identity, cache_hit=True, svg_sha256=hashlib.sha256(data).hexdigest())
    started = time.perf_counter()
    data = api.trace(square, config)
    atomic(cached, data)
    return data, dict(
        identity,
        cache_hit=False,
        svg_sha256=hashlib.sha256(data).hexdigest(),
        inference_seconds=round(time.perf_counter() - started, 3),
    )


def trace_locked(square, home, fresh):
    meta = read_json(home / "ready.json")
    identity = {k: meta[k] for k in ("backend", "repo", "revision", "precision", "engine", "manifest_sha256")}
    weights = home / "weights"
    worker = ROOT / "scripts/infer_metal_q8.py"
    key = digest(square.read_bytes(), identity["revision"].encode(), worker.read_bytes(),
                 meta["lock_sha256"].encode(), b"metal-q8-v1")
    cached = home / "traces" / (key + ".svg")
    if cached.is_file() and not fresh:
        data = cached.read_bytes()
        svg_tree(data)
        return data, dict(identity, cache_hit=True, svg_sha256=hashlib.sha256(data).hexdigest())

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "actor.svg"
        metrics = Path(scratch) / "metrics.json"
        py = str(home / "venv/bin/python")
        cmd = [py, str(worker), str(weights), str(square.resolve()), str(out), str(metrics)]
        env = dict(render_env(), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        subprocess.run(cmd, cwd=weights, env=env, check=True, timeout=1200)
        data = out.read_bytes()
        svg_tree(data)
        identity.update(read_json(metrics))
        atomic(cached, data)
    return data, dict(identity, cache_hit=False, svg_sha256=hashlib.sha256(data).hexdigest())
