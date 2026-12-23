"""Extract an actor locally using the macOS Vision framework."""

import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from unlimited_motion.io import ROOT


def available():
    version = platform.mac_ver()[0].split(".")[0]
    return bool(version.isdecimal() and int(version) >= 14 and shutil.which("swift"))


def isolate(image):
    from PIL import Image, ImageOps

    if not available():
        raise ValueError("自动抠图需要 macOS 14 或更新版本和 Swift。可关闭自动抠图并上传透明 PNG。")
    prepared = ImageOps.exif_transpose(image).copy()
    prepared.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    with tempfile.TemporaryDirectory(prefix="motion-cutout-") as scratch:
        source = Path(scratch) / "source.png"
        output = Path(scratch) / "subject.png"
        prepared.save(source)
        try:
            run = subprocess.run(["swift", str(ROOT / "scripts/remove_background.swift"), str(source), str(output)],
                                 capture_output=True, timeout=45)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("自动抠图超时。请重试，或关闭自动抠图后上传透明 PNG。") from exc
        if run.returncode == 2:
            raise ValueError("未识别到明显主体。请换一张主体清晰的图片，或关闭自动抠图后重试。")
        if run.returncode:
            raise RuntimeError("本机自动抠图失败。请重试，或关闭自动抠图后重试。")
        with Image.open(output) as cutout:
            result = cutout.convert("RGBA")
    alpha = result.getchannel("A")
    low, high = alpha.getextrema()
    if low == 255 or high == 0:
        raise ValueError("抠图没有获得可用的主体轮廓。请换一张主体清晰的图片。")
    return result
