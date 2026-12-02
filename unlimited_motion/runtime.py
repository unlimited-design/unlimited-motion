"""Prepare the render and model interpreters without changing the host Python."""
import fcntl
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .io import ROOT


def cache_home():
    override = os.environ.get("UNLIMITED_MOTION_HOME")
    if override:
        return Path(override).expanduser().resolve()
    default = Path.home() / ("Library/Caches" if sys.platform == "darwin" else ".cache")
    return Path(os.environ.get("XDG_CACHE_HOME") or default) / "unlimited-motion"


def missing_render():
    missing = []
    try:
        import numpy
        from PIL import Image
        from PIL import __version__ as pillow_version
        if not (1, 26) <= tuple(map(int, numpy.__version__.split(".")[:2])) < (3,):
            missing.append("numpy")
        if not (10, 1) <= tuple(map(int, pillow_version.split(".")[:2])) < (14,):
            missing.append("Pillow")
    except (ImportError, OSError, ValueError):
        missing.append("compatible NumPy and Pillow")
    if not shutil.which("rsvg-convert"):
        try:
            from resvg_py import svg_to_bytes
        except (ImportError, OSError):
            missing.append("SVG rasterizer")
    if not shutil.which("ffmpeg"):
        try:
            ffmpeg_executable()
        except (ImportError, OSError, RuntimeError):
            missing.append("FFmpeg")
    return missing


def ffmpeg_executable():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def render_python(argv, inspect_only=False):
    """Reuse a working installation. Never install anything just to inspect it."""
    if not missing_render():
        return
    env = cache_home() / "render" / (sys.implementation.cache_tag + "-" + platform.machine())
    py = env / "bin/python"

    def usable():
        return py.is_file() and subprocess.run(
            [str(py), "-m", "unlimited_motion.runtime"], check=False,
        ).returncode == 0

    if not usable():
        if inspect_only:
            return
        env.parent.mkdir(parents=True, exist_ok=True)
        with (env.parent / (env.name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not usable():
                print("Preparing private render environment…", file=sys.stderr, flush=True)
                deps = ["-r", str(ROOT / "requirements.txt")]
                if not shutil.which("rsvg-convert"):
                    deps.append("resvg-py==0.5.0")
                if not shutil.which("ffmpeg"):
                    deps.append("imageio-ffmpeg==0.6.0")
                if not py.is_file():
                    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(env)], check=True)
                has_pip = subprocess.run([str(py), "-c", "import pip"],
                                         stderr=subprocess.DEVNULL).returncode == 0
                if not has_pip:
                    has_pip = subprocess.run([str(py), "-m", "ensurepip"], check=False).returncode == 0
                if has_pip:
                    installer = [str(py), "-m", "pip", "--disable-pip-version-check", "install"]
                elif shutil.which("uv"):
                    installer = ["uv", "pip", "install", "--python", str(py)]
                else:
                    raise RuntimeError("The skill host needs Python with ensurepip or uv to provision packages")
                subprocess.run([*installer, "--only-binary", ":all:", *deps], check=True)
                if not usable():
                    raise RuntimeError("The private render environment failed its dependency check")
    os.execv(str(py), [str(py), "-m", "unlimited_motion", *argv])


def model_venv(env, allow_311=False):
    if (env / "bin/python").is_file():
        return
    versions = [(3, 12), (3, 11)] if allow_311 else [(3, 12)]
    for major, minor in versions:
        python = sys.executable if sys.version_info[:2] == (major, minor) else shutil.which(f"python{major}.{minor}")
        if python:
            subprocess.run([python, "-m", "venv", str(env)], check=True)
            return
    uv = shutil.which("uv")
    if not uv:
        # Model setup holds a per-backend lock. This helper lives under that lock.
        helper = env.parent / "python-manager"
        uv = str(helper / "bin/uv")
        if not Path(uv).is_file():
            subprocess.run([sys.executable, "-m", "venv", str(helper)], check=True)
            subprocess.run([str(helper / "bin/python"), "-m", "pip", "install",
                            "--only-binary", ":all:", "uv>=0.6,<1"], check=True)
    subprocess.run([uv, "venv", "--seed", "--python", "3.12", str(env)], check=True)


if __name__ == "__main__":
    sys.exit(bool(missing_render()))
