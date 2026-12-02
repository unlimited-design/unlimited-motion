"""Isolated model installs. Rendering never imports a machine-learning framework."""
import fcntl
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import metal
from .io import ROOT, digest, svg_tree, write_json, read_json, atomic

MODELS = {
    "metal": ("baidu/Unlimited-SVG", metal.REVISION),
    "cuda": ("baidu/Unlimited-SVG", "b639846504cd82058351bd2db65da17c4a848b6c"),
    "mlx": ("Xylolabs/Unlimited-SVG-MLX-4bit", "020c7dc41b7843b4e2b2a7c9ad3ac73e8aca1882"),
}


def native():
    host = (platform.system(), platform.machine())
    if host == ("Darwin", "arm64"):
        return "metal"
    if host == ("Linux", "x86_64") and shutil.which("nvidia-smi"):
        return "cuda"
    raise ValueError("Model setup needs Apple Silicon or x86-64 Linux with a BF16 CUDA GPU. SVG imports can render here.")


def model_home():
    return Path(os.environ.get("UNLIMITED_MOTION_HOME", ROOT / ".models")).resolve()


def ready(home, backend):
    if backend == "metal":
        return metal.ready(home)
    return all((home / name).is_file() for name in ("ready.json", "venv/bin/python", "weights/config.json"))


def setup(backend=None, weights_dir=None):
    backend = backend or native()
    if weights_dir and backend != "metal":
        raise ValueError("--weights-dir applies to the Metal BF16 backend")
    repo, rev = MODELS[backend]
    home = model_home() / backend
    home.mkdir(parents=True, exist_ok=True)
    with (home/".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ready(home, backend):
            if not weights_dir or str(Path(weights_dir).expanduser().resolve()) == read_json(home/"ready.json")["weights"]:
                return home
        if backend == "metal":
            return metal.install(home, weights_dir)
        return install(home,backend,repo,rev)


def install(home,backend,repo,rev):
    env = home / "venv"
    py = env / "bin/python"
    if not py.exists():
        runtime = shutil.which("python3.12") or (shutil.which("python3.11") if backend == "mlx" else None)
        if runtime:
            subprocess.run([runtime, "-m", "venv", str(env)], check=True)
        else:
            subprocess.run(["uv", "venv", "--seed", "--python", "3.12", str(env)], check=True)
    deps = ["mlx-vlm==0.8.1", "pillow", "huggingface_hub"] if backend == "mlx" else [
        "torch==2.6.0","torchvision==0.21.0","transformers==4.46.3","tokenizers==0.20.3",
        "safetensors==0.8.0","pillow==13.0.0","einops==0.8.2","addict==2.4.0",
        "easydict==1.14","accelerate==1.16.0","requests==2.34.2","huggingface_hub==0.36.0",
    ]
    subprocess.run([str(py),"-m","pip","--disable-pip-version-check","install","--retries","1",*deps], check=True)
    if backend == "cuda":
        subprocess.run([str(py), "-c", "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA device required'"], check=True)
    # Resolve a short upstream commit only once, then fetch the immutable full revision.
    fetch = """from huggingface_hub import HfApi, snapshot_download
import sys
repo,rev,dest=sys.argv[1:]
sha=HfApi().model_info(repo,revision=rev).sha
assert sha.startswith(rev)
snapshot_download(repo, revision=sha, local_dir=dest, ignore_patterns=['assets/*'])
print(sha)
"""
    full = subprocess.check_output([str(py),"-c",fetch,repo,rev,str(home/"weights")], text=True).splitlines()[-1]
    write_json(home / "ready.json", {"backend":backend, "repo":repo, "revision":full})
    return home


def trace(square, backend=None, fresh=False):
    backend = backend or native()
    home = setup(backend)
    # Serialize one-shot loads so simultaneous jobs share a cached result and fit in GPU memory.
    with (home / ".inference.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return trace_locked(square, backend, home, fresh)


def trace_locked(square, backend, home, fresh):
    meta = read_json(home / "ready.json")
    identity = {k: meta[k] for k in ("backend", "repo", "revision", "precision", "engine") if k in meta}
    weights = Path(meta["weights"]) if backend == "metal" else home / "weights"
    if backend == "metal":
        identity["weight_sha256"] = metal.manifest()[metal.WEIGHT]
        key = digest(square.read_bytes(), identity["revision"].encode(),
                     meta["lock_sha256"].encode(), b"metal-bf16-v1")
    else:
        key = digest(square.read_bytes(), meta["revision"].encode(), b"trace-v1")
    cached = home / "traces" / (key + ".svg")
    if cached.is_file() and not fresh:
        data = cached.read_bytes()
        svg_tree(data)
        return data, dict(identity, cache_hit=True, svg_sha256=hashlib.sha256(data).hexdigest())

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "actor.svg"
        metrics = Path(scratch) / "metrics.json"
        py = str(home / "venv/bin/python")
        if backend == "metal":
            cmd = [py, str(ROOT / "scripts/infer_metal.py"), str(weights), str(square.resolve()), str(out), str(metrics)]
        elif backend == "mlx":
            cmd = [py, str(weights / "unlimited_svg_mlx.py"), str(square.resolve()), "--out", str(out)]
        else:
            cmd = [py, str(ROOT / "scripts/infer_cuda.py"), str(weights), str(square.resolve()), str(out)]
        subprocess.run(cmd, cwd=weights, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}, check=True)
        data = out.read_bytes()
        svg_tree(data)
        if backend == "metal":
            identity.update(read_json(metrics))
        atomic(cached, data)
    return data, dict(identity, cache_hit=False, svg_sha256=hashlib.sha256(data).hexdigest())
