"""Cache directory and FFmpeg discovery."""
import os
from pathlib import Path
import shutil
import sys
import subprocess


def cache_home():
    override = os.environ.get("UNLIMITED_MOTION_HOME")
    if override:
        return Path(override).expanduser().resolve()
    default = Path.home() / ("Library/Caches" if sys.platform == "darwin" else ".cache")
    return Path(os.environ.get("XDG_CACHE_HOME") or default) / "unlimited-motion"


def ffmpeg_executable():
    executable = shutil.which("ffmpeg")
    # Remotion's macOS compositor binary is tied to its working directory
    # and codec subset. Use the self-contained encoder for standalone jobs.
    if executable and "@remotion" not in Path(executable).parts:
        return executable
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def model_venv(env):
    if (env / "bin/python").is_file():
        return
    versions = [(3, 12)]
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
