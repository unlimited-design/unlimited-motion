"""Install and verify the Unlimited-SVG MLX Q8 checkpoint for Apple Metal."""
import ctypes
import hashlib
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from .runtime import model_venv
from .settings import ModelKeys
from .io import ROOT, read_json, write_json

REPO = "anionex/Unlimited-SVG-MLX-Q8"
REVISION = "29d298999cc052064fc4ba3114164f091a1002fc"
MS_REVISION = "8398af21c22525be9c9edaf8643720473d6bf45c"
SHARDS = {f"model-{n:05}-of-00007.safetensors": size for n, size in enumerate(
    [554599535, 589257852, 574811110, 574811151, 589257814, 598327666, 75652395], 1)}
PACKAGE = ROOT / "runtime" / "metal"
BLOCK = 32 * 1024 * 1024
SOURCES = (
    f"https://modelscope.cn/models/Anionex/Unlimited-SVG-MLX-Q8/resolve/{MS_REVISION}",
    f"https://huggingface.co/Anionex/Unlimited-SVG-MLX-Q8/resolve/{REVISION}",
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
            (line.split() for line in (PACKAGE / "q8.sha256").read_text().splitlines())}


def signatures(directory):
    result = {}
    for name in manifest():
        stat = (directory / name).stat()
        result[name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return result


def directory():
    return (ROOT / Path(ModelKeys().get("UNLIMITED_SVG_Q8_DIR") or ".models/unlimited-svg-q8").expanduser()).resolve()


def ready(home):
    try:
        record = read_json(home / "ready.json")
        weights = Path(record["weights"])
        return (weights == home / "weights" and record["revision"] == REVISION
                and record["manifest_sha256"] == sha256(PACKAGE / "q8.sha256")
                and record["lock_sha256"] == sha256(PACKAGE / "requirements.lock")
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
            print(f"Q8 weights {offset / total:.0%}", file=sys.stderr, flush=True)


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
                if name in SHARDS:
                    if partial.exists() and partial.stat().st_size > SHARDS[name]:
                        partial.unlink()
                    receive_weight(f"{base}/{name}", partial, SHARDS[name])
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
    model_venv(env)
    subprocess.run([str(py), "-m", "ensurepip"], check=True)
    cmd = [str(py), "-m", "pip", "--disable-pip-version-check", "install",
           "--timeout", "90", "--retries", "3"]
    # Older bundled pip releases reject optional MLX audio dependency markers.
    subprocess.run([*cmd, "--only-binary", ":all:", "--require-hashes",
                    "-r", str(PACKAGE / "pip.lock")], check=True)
    # The complete dependency closure is locked. The local wheel listing avoids
    # a second dependency resolution against changing index metadata at setup time.
    subprocess.run([*cmd, "--no-index", "--find-links", str(PACKAGE / "wheels.html"),
                    "--no-deps", "--only-binary", ":all:", "--require-hashes", "-r", str(lock)], check=True)
    subprocess.run([str(py), "-c",
                    "import mlx.core as mx; from unlimited_svg_mlx import UnlimitedSVG; "
                    "assert mx.metal.is_available(), 'No Metal GPU is available to MLX'; "
                    "mx.set_default_device(mx.gpu); mx.eval(mx.array([1]) + 1)"], check=True)


def install():
    if not gpu_available():
        raise RuntimeError("Unlimited-SVG MLX Q8 需要 Apple Silicon 和 Metal GPU")
    import fcntl
    home = directory()
    weights = home / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    with (home / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        runtime(home)
        for name, expected in manifest().items():
            fetch_file(weights, name, expected)
        write_json(home / "ready.json", {
            "backend": "mlx-q8", "repo": REPO, "revision": REVISION, "precision": "q8",
            "engine": "unlimited-svg-mlx==0.1.0", "lock_sha256": sha256(PACKAGE / "requirements.lock"),
            "manifest_sha256": sha256(PACKAGE / "q8.sha256"),
            "weights": str(weights), "files": signatures(weights),
        })
    return home


def prerequisites():
    if not gpu_available():
        return ["本地 Unlimited-SVG MLX Q8 需要 Apple Silicon 和 Metal GPU"]
    if not ready(directory()):
        return ["请在项目目录执行 python -m motion.metal 安装或校验 MLX Q8"]
    return []


if __name__ == "__main__":
    print("Installed", install())
