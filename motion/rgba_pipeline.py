from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .vectorize import isolate_uploaded_image

FORBIDDEN_NONCOMMERCIAL_MATTERS = frozenset({"rmbg-2.0", "briaai/rmbg-2.0"})

AP10K_JOINT_NAMES = (
    "L_Eye", "R_Eye", "Nose", "Neck", "Root_of_tail",
    "L_Shoulder", "L_Elbow", "L_F_Paw",
    "R_Shoulder", "R_Elbow", "R_F_Paw",
    "L_Hip", "L_Knee", "L_B_Paw",
    "R_Hip", "R_Knee", "R_B_Paw",
)

_BIREFNET_SESSION = None
_WHOLEBODY_DETECTOR = None
_ANIMAL_DETECTOR = None


ArchetypeId = Literal[
    "biped_human",
    "biped_bust",
    "biped_anthro",
    "quadruped",
    "avian_aquatic",
    "botanical_prop",
]


def normalize_archetype(
    kind: str = "human",
    *,
    framing: str = "auto",
    target_action: str = "full",
    anthro: bool = False,
) -> ArchetypeId:
    """Resolve user/VLM coarse kind + framing + target shot action into one of the 6 canonical archetypes."""
    k = (kind or "human").strip().lower()
    if k in get_args(ArchetypeId):
        return k  # type: ignore[return-value]
    if k in ("tree", "plant", "botanical", "prop", "object"):
        return "botanical_prop"
    if k in ("bird", "avian", "fish", "aquatic", "butterfly"):
        return "avian_aquatic"
    if k in ("animal", "dog", "cat", "fox", "horse", "panda", "dinosaur", "corgi", "puppy", "kitten"):
        return "biped_anthro" if anthro else "quadruped"
    # Human family: distinguish bust preservation vs full-body walk/action
    fr = (framing or "auto").strip().lower()
    act = (target_action or "full").strip().lower()
    if fr in ("upper-body", "bust", "headshot") and act in ("bust", "bust_talk", "talking_head", "preserve", "upper-body"):
        return "biped_bust"
    return "biped_human"


def _to_pil_rgb(image: str | Path | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    with Image.open(image) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


# ---------------------------------------------------------------------------
# Stage 2A: Foreground matting
# ---------------------------------------------------------------------------
def matte_subject_birefnet(
    image: str | Path | Image.Image,
    *,
    backend: str = "auto",
    model_name: str = "birefnet-general",
) -> tuple[Image.Image, dict[str, Any]]:
    """Matte foreground subject to RGBA using optional BiRefNet-general ONNX.

    Falls back to deterministic border-connected isolation when ``rembg`` is not installed
    in lightweight CI environments. Explicitly blocks non-commercial RMBG-2.0.
    """
    if (model_name or "").strip().lower() in FORBIDDEN_NONCOMMERCIAL_MATTERS:
        raise ValueError(f"Non-commercial matting model '{model_name}' is forbidden; use 'birefnet-general'.")

    rgb = _to_pil_rgb(image)
    used_backend = "fallback-floodfill"

    if backend in ("auto", "birefnet"):
        try:
            global _BIREFNET_SESSION
            from rembg import new_session, remove  # type: ignore

            if _BIREFNET_SESSION is None:
                _BIREFNET_SESSION = new_session(model_name)
            rgba = remove(rgb, session=_BIREFNET_SESSION).convert("RGBA")
            used_backend = f"rembg:{model_name}"
        except Exception:
            from . import background

            if background.available():
                matted = background.isolate(rgb).convert("RGBA")
                if matted.getchannel("A").getbbox():
                    rgba = matted
                    used_backend = "apple-vision"
                elif backend == "birefnet":
                    raise
                else:
                    rgba = isolate_uploaded_image(rgb, clean_debris=True, dehalo=True).convert("RGBA")
            elif backend == "birefnet":
                raise
            else:
                rgba = isolate_uploaded_image(rgb, clean_debris=True, dehalo=True).convert("RGBA")
    else:
        rgba = isolate_uploaded_image(rgb, clean_debris=True, dehalo=True).convert("RGBA")

    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    fg_ratio = float((alpha > 128).mean())
    soft_edge_ratio = float(((alpha > 10) & (alpha < 245)).mean())
    return rgba, {
        "backend": used_backend,
        "license": "MIT" if used_backend == "fallback-floodfill" else "unknown",
        "size": [int(rgba.width), int(rgba.height)],
        "fg_ratio": round(fg_ratio, 4),
        "soft_edge_ratio": round(soft_edge_ratio, 4),
    }


# ---------------------------------------------------------------------------
# Stage 2B: Keypoint-First Detection BEFORE Layer Splitting
# ---------------------------------------------------------------------------
def _heuristic_keypoints(rgba: Image.Image, archetype: str) -> dict[str, Any]:
    """Deterministic silhouette-fitted keypoints fallback when rtmlib is not installed."""
    alpha = np.asarray(rgba.convert("RGBA").getchannel("A"), dtype=np.uint8) > 32
    h, w = alpha.shape
    ys, xs = np.nonzero(alpha)
    if ys.size == 0:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    cx = x0 + 0.5 * bw

    if archetype == "quadruped":
        pts = np.array([
            [x0 + 0.80 * bw, y0 + 0.28 * bh],  # L_Eye
            [x0 + 0.76 * bw, y0 + 0.29 * bh],  # R_Eye
            [x0 + 0.90 * bw, y0 + 0.36 * bh],  # Nose
            [x0 + 0.68 * bw, y0 + 0.44 * bh],  # Neck
            [x0 + 0.26 * bw, y0 + 0.46 * bh],  # Root_of_tail
            [x0 + 0.72 * bw, y0 + 0.64 * bh],  # L_Shoulder
            [x0 + 0.73 * bw, y0 + 0.78 * bh],  # L_Elbow
            [x0 + 0.75 * bw, y0 + 0.92 * bh],  # L_F_Paw
            [x0 + 0.64 * bw, y0 + 0.65 * bh],  # R_Shoulder
            [x0 + 0.65 * bw, y0 + 0.80 * bh],  # R_Elbow
            [x0 + 0.67 * bw, y0 + 0.96 * bh],  # R_F_Paw
            [x0 + 0.42 * bw, y0 + 0.64 * bh],  # L_Hip
            [x0 + 0.38 * bw, y0 + 0.78 * bh],  # L_Knee
            [x0 + 0.42 * bw, y0 + 0.92 * bh],  # L_B_Paw
            [x0 + 0.32 * bw, y0 + 0.65 * bh],  # R_Hip
            [x0 + 0.26 * bw, y0 + 0.80 * bh],  # R_Knee
            [x0 + 0.29 * bw, y0 + 0.96 * bh],  # R_B_Paw
        ], dtype=np.float32)
        return {
            "backend": "heuristic-quadruped",
            "archetype": archetype,
            "names": list(AP10K_JOINT_NAMES),
            "keypoints": pts.tolist(),
            "scores": [0.75] * len(pts),
            "face_bbox": None,
        }

    # Human 133-pt synthetic placeholder grounded in foreground bbox
    pts = np.zeros((133, 2), dtype=np.float32)
    scores = np.zeros((133,), dtype=np.float32)
    # Body (0..16)
    pts[0] = [cx, y0 + 0.16 * bh]            # nose
    pts[5] = [cx + 0.24 * bw, y0 + 0.30 * bh]  # l_shoulder
    pts[6] = [cx - 0.24 * bw, y0 + 0.30 * bh]  # r_shoulder
    pts[7] = [cx + 0.32 * bw, y0 + 0.48 * bh]  # l_elbow
    pts[8] = [cx - 0.32 * bw, y0 + 0.48 * bh]  # r_elbow
    pts[9] = [cx + 0.34 * bw, y0 + 0.62 * bh]  # l_wrist
    pts[10] = [cx - 0.34 * bw, y0 + 0.62 * bh] # r_wrist
    pts[11] = [cx + 0.12 * bw, y0 + 0.56 * bh] # l_hip
    pts[12] = [cx - 0.12 * bw, y0 + 0.56 * bh] # r_hip
    pts[13] = [cx + 0.12 * bw, y0 + 0.76 * bh] # l_knee
    pts[14] = [cx - 0.12 * bw, y0 + 0.76 * bh] # r_knee
    pts[15] = [cx + 0.12 * bw, y0 + 0.95 * bh] # l_ankle
    pts[16] = [cx - 0.12 * bw, y0 + 0.95 * bh] # r_ankle
    scores[:17] = 0.75
    # 68 face landmarks (23..90) in upper oval
    f_cx, f_cy = cx, y0 + 0.18 * bh
    f_rx, f_ry = 0.18 * bw, 0.12 * bh
    for idx in range(68):
        ang = (idx / 68.0) * 2.0 * np.pi
        pts[23 + idx] = [f_cx + f_rx * np.cos(ang), f_cy + f_ry * np.sin(ang)]
        scores[23 + idx] = 0.75
    pts[31] = [f_cx, f_cy + f_ry]  # chin
    return {
        "backend": "heuristic-wholebody-133",
        "archetype": archetype,
        "names": None,
        "keypoints": pts.tolist(),
        "scores": scores.tolist(),
        "face_bbox": [
            round(float(f_cx - f_rx), 1),
            round(float(f_cy - f_ry), 1),
            round(float(f_cx + f_rx), 1),
            round(float(f_cy + f_ry), 1),
        ],
    }


def detect_pose_keypoints(
    image: str | Path | Image.Image,
    *,
    archetype: str = "biped_human",
    backend: str = "auto",
) -> dict[str, Any]:
    """Detect keypoints BEFORE amodal layer decomposition to guarantee left/right limb consistency."""
    arch = normalize_archetype(archetype)
    rgba = image.convert("RGBA") if isinstance(image, Image.Image) else Image.open(image).convert("RGBA")

    if arch == "botanical_prop":
        return {
            "backend": "none-botanical",
            "archetype": arch,
            "names": [],
            "keypoints": [],
            "scores": [],
            "face_bbox": None,
        }

    if backend in ("auto", "rtmlib"):
        try:
            import cv2  # type: ignore
            from rtmlib import Animal, Wholebody  # type: ignore

            rgb_arr = np.asarray(rgba.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

            if arch == "quadruped":
                global _ANIMAL_DETECTOR
                if _ANIMAL_DETECTOR is None:
                    _ANIMAL_DETECTOR = Animal(mode="balanced", backend="onnxruntime", device="cpu")
                kpts, scores = _ANIMAL_DETECTOR(bgr)
                if len(kpts) > 0:
                    return {
                        "backend": "rtmlib:vitpose-apt36k",
                        "archetype": arch,
                        "names": list(AP10K_JOINT_NAMES),
                        "keypoints": kpts[0].tolist(),
                        "scores": scores[0].tolist(),
                        "face_bbox": None,
                    }
            else:
                global _WHOLEBODY_DETECTOR
                if _WHOLEBODY_DETECTOR is None:
                    _WHOLEBODY_DETECTOR = Wholebody(to_openpose=False, mode="balanced", backend="onnxruntime", device="cpu")
                kpts, scores = _WHOLEBODY_DETECTOR(bgr)
                if len(kpts) > 0:
                    face = kpts[0][23:91]
                    fb = [
                        round(float(face[:, 0].min()), 1),
                        round(float(face[:, 1].min()), 1),
                        round(float(face[:, 0].max()), 1),
                        round(float(face[:, 1].max()), 1),
                    ]
                    return {
                        "backend": "rtmlib:dwpose-133",
                        "archetype": arch,
                        "names": None,
                        "keypoints": kpts[0].tolist(),
                        "scores": scores[0].tolist(),
                        "face_bbox": fb,
                    }
        except Exception:
            if backend == "rtmlib":
                raise

    return _heuristic_keypoints(rgba, arch)


# ---------------------------------------------------------------------------
# Stage 2C: Keypoint-Guided Amodal Layer Decomposition -> Standard 2D Character Pack
# ---------------------------------------------------------------------------
