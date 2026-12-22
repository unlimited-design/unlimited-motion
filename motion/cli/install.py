"""Acceptance checks used by the install entry point."""
import subprocess
import tempfile
from pathlib import Path

from . import backend, metal
from ..io import ROOT, raster
from .runtime import ffmpeg_executable


def check_device(engine):
    if engine in ("metal", "mlx") and not metal.gpu_available():
        raise RuntimeError("The skill host cannot access a Metal GPU. Local image inference needs GPU access in this process.")
    if engine == "cuda":
        devices = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, text=True, check=True)
        if not any(line.startswith("GPU ") for line in devices.stdout.splitlines()):
            raise RuntimeError("The skill host cannot see an NVIDIA GPU")


def verify_render():
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 16"><rect width="16" height="16" fill="red"/></svg>'
    frame = raster(svg, 32, 16)
    if frame.size != (32, 16) or frame.getpixel((5, 8)) != (255, 0, 0, 255) or frame.getpixel((25, 8))[3]:
        raise RuntimeError("SVG rasterizer failed the size, color or transparency check")
    with tempfile.TemporaryDirectory() as scratch:
        movie = Path(scratch) / "test.mp4"
        ffmpeg = ffmpeg_executable()
        subprocess.run([ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "32x16",
                        "-i", "pipe:0", "-frames:v", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(movie)], input=frame.convert("RGB").tobytes(), check=True)
        decoded = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(movie), "-frames:v", "1",
                                           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        if len(decoded) != 32 * 16 * 3:
            raise RuntimeError("H.264 round trip produced an incomplete frame")


def verify_model(engine, weights_dir=None):
    from .actor import prepare_reference
    if weights_dir:
        backend.setup(engine, weights_dir)
    with tempfile.TemporaryDirectory() as scratch:
        square = Path(scratch) / "reference.png"
        prepare_reference(ROOT / "examples/metal-buoy/buoy.png", square, Path(scratch) / "matte.png")
        svg, meta = backend.trace(square, engine, fresh=True)
        if meta["cache_hit"] or (engine == "metal" and meta.get("device") != "metal-gpu"):
            raise RuntimeError("The sample did not produce a fresh result on the requested backend")
        if not raster(svg, 64, 64).getbbox():
            raise RuntimeError("The model sample produced an empty drawing")
    return meta
