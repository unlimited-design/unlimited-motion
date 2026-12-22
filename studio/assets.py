"""Studio asset preparation via the configured GPU service."""
from __future__ import annotations

import base64
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


def _has_meaningful_transparency(img: Image.Image) -> bool:
    alpha = np.asarray(img.getchannel("A"), dtype=np.uint8)
    transparent_ratio = float(np.mean(alpha < 245))
    return transparent_ratio > 0.04


def _trim_transparent_bbox(img: Image.Image, pad: int = 4) -> Image.Image:
    alpha = np.asarray(img.getchannel("A"), dtype=np.uint8)
    ys, xs = np.where(alpha > 16)
    if len(xs) == 0 or len(ys) == 0:
        return img
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(img.width, int(xs.max()) + 1 + pad)
    y1 = min(img.height, int(ys.max()) + 1 + pad)
    return img.crop((x0, y0, x1, y1))


_matte_slot = threading.Lock()


def _matte_local(img: Image.Image) -> tuple[Image.Image, bool]:
    from motion.rgba_pipeline import matte_subject_birefnet
    max_upload = 1600
    if max(img.width, img.height) > max_upload:
        scale = max_upload / float(max(img.width, img.height))
        img = img.resize(
            (int(round(img.width * scale)), int(round(img.height * scale))),
            Image.Resampling.LANCZOS,
        )
    rgb = img.convert("RGB")
    with _matte_slot:
        matted, _ = matte_subject_birefnet(rgb)
    return _trim_transparent_bbox(matted), True


def _extract_palette(img: Image.Image, max_colors: int = 5) -> list[str]:
    """Extract representative hex colors from visible (non-transparent) pixels locally."""
    rgba = img.convert("RGBA").resize((96, 96), Image.Resampling.BILINEAR)
    arr = np.asarray(rgba, dtype=np.uint8).reshape(-1, 4)
    vis = arr[arr[:, 3] > 128][:, :3]
    if len(vis) == 0:
        vis = arr[:, :3]
    # Quantize to 24-step buckets for fast deterministic palette summary
    quant = (vis // 24) * 24 + 12
    colors, counts = np.unique(quant, axis=0, return_counts=True)
    order = np.argsort(-counts)
    palette: list[str] = []
    for idx in order:
        r, g, b = (int(v) for v in colors[idx])
        hx = f"#{min(r,255):02x}{min(g,255):02x}{min(b,255):02x}"
        if hx not in palette:
            palette.append(hx)
        if len(palette) >= max_colors:
            break
    return palette


_SUBJECT = re.compile(
    r"(?P<human>讲解员|主持人|男孩|女孩|女孩儿|女生|男生|小朋友|女人|男人|的人|人物|人像|老师|小孩|妈妈|爸爸|潜水员)"
    r"|(?P<animal>小狗|狗狗|狗|犬|熊猫|猫|兔|狐狸|松鼠|小马|小鹿|长颈鹿|白虎|猞猁|斑马|老虎|狮子|大象|鸟|蝴蝶|"
    r"螃蟹|寄居蟹|小蟹|河蟹|海蟹|蟹|龙虾|海龟|乌龟|企鹅|鲸鱼|海豚|海豹|水母|章鱼|海星|灯笼鱼|金鱼|小鱼|鱼|青蛙|小鸭|鸭子|天鹅|小鸡|刺猬|小鼠|老鼠|仓鼠|猫头鹰|小鸟|猴子|小猴|小熊|棕熊|北极熊|小猪|小羊|绵羊|小牛|奶牛|恐龙|"
    r"\b(?:dogs?|pupp(?:y|ies)|cats?|kittens?|rabbits?|horses?|crabs?|turtles?|whales?|dolphins?|birds?|frogs?|ducks?|bears?|monkeys?)\b)"
    r"|(?P<object>汽车|小车|自行车|水杯|杯子|玻璃杯|风筝|气球|玩具车|机器人|时钟|闹钟|箱子|皮球|足球|音叉|台球|风向标|积木|传送带|红球|蓝球|红车|蓝车|红箱|蓝箱|码头|风车|纸鹤|车票)",
    re.I,
)


def subject_hint(topic: str) -> str:
    """Use the first named actor, not a face detector hit on a pet or prop."""
    match = _SUBJECT.search(topic)
    return match.lastgroup if match else "unknown"


def prepare_local_asset(
    image_path: Path,
    out_dir: Path,
    *,
    name: str = "subject",
    auto_matte: bool = True,
    subject_kind: str = "unknown",
    face_tracking: bool = True,
) -> dict[str, Any]:
    """Prepare a local image as an embeddable transparent PNG data URI (uses local inference)."""
    src = Path(image_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input image not found: {src}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as opened:
        img = ImageOps.exif_transpose(opened).convert("RGBA")
    matted = False

    if auto_matte and not _has_meaningful_transparency(img):
        img, matted = _matte_local(img)
    elif _has_meaningful_transparency(img):
        img = _trim_transparent_bbox(img)
        matted = True

    palette = _extract_palette(img)

    # Limit extreme resolution while preserving crispness for 1280x720 composition
    max_dim = 840
    if max(img.width, img.height) > max_dim:
        scale = max_dim / float(max(img.width, img.height))
        img = img.resize(
            (int(round(img.width * scale)), int(round(img.height * scale))),
            Image.Resampling.LANCZOS,
        )

    out_png = out_dir / f"{name}.png"
    img.save(out_png, format="PNG")
    raw = out_png.read_bytes()
    data_uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    from .speaker_rig import detect_face_rig

    face_rig = detect_face_rig(out_png) if face_tracking and subject_kind in ("human", "unknown") else None
    return {
        "name": name,
        "path": str(out_png),
        "width": img.width,
        "height": img.height,
        "aspect": round(img.width / max(img.height, 1), 4),
        "matted_transparent": matted,
        "palette": palette,
        "face_rig": face_rig,
        "subject_kind": subject_kind,
        "data_uri": data_uri,
    }
