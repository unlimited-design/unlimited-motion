"""Install and verify the original Unlimited-SVG BF16 checkpoint for Apple Metal."""
import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from .io import ROOT, read_json, write_json

REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
MS_REVISION = "7afd4592d56cfcf2a2a970afd4872567cfacf04f"
WEIGHT = "model-00001-of-000001.safetensors"
WEIGHT_BYTES = 6_672_547_088
PACKAGE = ROOT / "runtime" / "metal"
BLOCK = 32 * 1024 * 1024
SOURCES = (
    f"https://modelscope.cn/models/baidu/Unlimited-SVG/resolve/{MS_REVISION}",
    f"https://huggingface.co/baidu/Unlimited-SVG/resolve/{REVISION}",
)


def gpu_available():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        return False
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        return bool(metal.MTLCreateSystemDefaultDevice())
    except OSError:
        return False


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def manifest():
    return {name: expected for expected, name in
            (line.split() for line in (PACKAGE / "bf16.sha256").read_text().splitlines())}


def signatures(directory):
    result = {}
    for name in manifest():
        stat = (directory / name).stat()
        result[name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return result


def ready(home):
    try:
        record = read_json(home / "ready.json")
        weights = Path(record["weights"])
        return (record["revision"] == REVISION and record["lock_sha256"] == sha256(PACKAGE / "requirements.lock")
                and (home / "venv/bin/python").is_file() and record["files"] == signatures(weights))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def receive_weight(url, partial, total):
    """Append validated HTTP ranges. Only a single range-sized buffer is needed on disk."""
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > total:
        raise ValueError("Partial checkpoint is larger than the expected weight")
    while offset < total:
        end = min(total, offset + BLOCK) - 1
        request = Request(url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=60) as response:
            if response.status == 206:
                header = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header)
                if not match:
                    raise ValueError(f"Unexpected Content-Range: {header}")
                first, last, size = map(int, match.groups())
                if first != offset or not first <= last <= end or size != total:
                    raise ValueError(f"Unexpected Content-Range: {header}")
                expected, mode = last - first + 1, "ab"
            elif response.status == 200 and (not response.headers.get("Content-Length") or
                                            int(response.headers["Content-Length"]) == total):
                # Some mirrors ignore Range. Their full response replaces any partial prefix.
                offset, expected, mode = 0, total, "wb"
            else:
                raise ValueError(f"Unexpected HTTP response {response.status} for checkpoint")
            with partial.open(mode) as out:
                remaining = expected
                while remaining:
                    data = response.read(min(1024 * 1024, remaining))
                    if not data:
                        raise OSError("Connection closed early. Received bytes kept for resume.")
                    out.write(data)
                    remaining -= len(data)
            offset += expected
            print(f"BF16 weights {offset / total:.0%}", file=sys.stderr, flush=True)


def fetch_file(directory, name, expected):
    from http.client import HTTPException
    dest = directory / name
    if dest.is_file() and sha256(dest) == expected:
        return
    partial = directory / (name + ".part")
    errors = []
    for base in SOURCES:
        for attempt in range(2):
            try:
                if name == WEIGHT:
                    if partial.exists() and partial.stat().st_size > WEIGHT_BYTES:
                        partial.unlink()
                    receive_weight(f"{base}/{name}", partial, WEIGHT_BYTES)
                else:
                    with urlopen(f"{base}/{name}", timeout=60) as src, partial.open("wb") as out:
                        shutil.copyfileobj(src, out)
                if sha256(partial) != expected:
                    partial.unlink()
                    raise ValueError("SHA-256 mismatch")
                partial.replace(dest)
                return
            except (OSError, URLError, ValueError, HTTPException) as exc:
                errors.append(f"{base}: {exc}")
                if attempt == 0:
                    time.sleep(1)
    raise RuntimeError(f"Failed to fetch {name}; retry setup to resume. " + " | ".join(errors))


def runtime(home):
    env = home / "venv"
    py = env / "bin/python"
    lock = PACKAGE / "requirements.lock"
    if not py.is_file():
        interpreter = shutil.which("python3.12")
        if interpreter:
            subprocess.run([interpreter, "-m", "venv", str(env)], check=True)
        elif shutil.which("uv"):
            subprocess.run(["uv", "venv", "--python", "3.12", str(env)], check=True)
        else:
            raise ValueError("Metal requires Python 3.12 or uv. On macOS: brew install uv")
    subprocess.run([str(py), "-m", "ensurepip"], check=True)
    cmd = [str(py), "-m", "pip", "--disable-pip-version-check", "install",
           "--timeout", "90", "--retries", "3"]
    # The complete dependency closure is locked. The local wheel listing avoids
    # a second dependency resolution against changing index metadata at setup time.
    subprocess.run([*cmd, "--no-index", "--find-links", str(PACKAGE / "wheels.html"),
                    "--no-deps", "--only-binary", ":all:", "--require-hashes", "-r", str(lock)], check=True)
    subprocess.run([str(py), "-c",
                    "import mlx.core as mx; from unlimited_svg_mlx import UnlimitedSVG; "
                    "assert mx.metal.is_available(), 'No Metal GPU is available to MLX'; "
                    "mx.set_default_device(mx.gpu); mx.eval(mx.array([1]) + 1)"], check=True)


def install(home, weights_dir=None):
    if not gpu_available():
        raise RuntimeError("No Metal GPU visible to this process. Run on an Apple Silicon Mac in a local desktop session.")
    borrowed = Path.home() / "Library/Caches/unlimited-svg-mac" / REVISION
    files = manifest()
    if weights_dir is None and all((borrowed / name).is_file() for name in files):
        weights_dir = borrowed
    weights = Path(weights_dir).expanduser().resolve() if weights_dir else home / "weights"
    if weights_dir:
        for name, expected in files.items():
            if not (weights / name).is_file() or sha256(weights / name) != expected:
                raise ValueError(f"Missing or mismatched BF16 checkpoint file: {weights / name}")
    runtime(home)
    if not weights_dir:
        weights.mkdir(parents=True, exist_ok=True)
        for name, expected in files.items():
            fetch_file(weights, name, expected)
    write_json(home / "ready.json", {
        "backend": "metal", "repo": "baidu/Unlimited-SVG", "revision": REVISION, "precision": "bf16",
        "engine": "unlimited-svg-mlx==0.1.0", "lock_sha256": sha256(PACKAGE / "requirements.lock"),
        "weights": str(weights), "files": signatures(weights),
    })
    return home
