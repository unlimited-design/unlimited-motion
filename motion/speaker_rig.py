"""Remote DWPose-133 face anchor detection & audio-driven lip-sync/blink envelope."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import wave

import numpy as np
from PIL import Image


def _median_rgb(arr: np.ndarray, cx: float, cy: float, r: int = 8) -> str:
    h, w = arr.shape[:2]
    x0, x1 = max(0, int(cx) - r), min(w, int(cx) + r + 1)
    y0, y1 = max(0, int(cy) - r), min(h, int(cy) + r + 1)
    patch = arr[y0:y1, x0:x1]
    if patch.size == 0:
        return "#e8cdb8"
    vis = patch[patch[:, :, 3] > 200] if patch.shape[2] == 4 else patch.reshape(-1, 3)
    if len(vis) == 0:
        return "#e8cdb8"
    med = np.median(vis[:, :3], axis=0)
    return f"#{int(med[0]):02x}{int(med[1]):02x}{int(med[2]):02x}"


def detect_face_rig(image_path: Path) -> dict[str, Any] | None:
    """Detect normalized eye & mouth anchors on an RGBA human illustration/portrait using DWPose-133."""
    from motion.rgba_pipeline import detect_pose_keypoints
    img = Image.open(image_path).convert("RGBA")
    w, h = img.size
    kp = detect_pose_keypoints(img, backend="rtmlib")
    if kp is None:
        return None
    try:
        pts = kp.get("keypoints")
        scores = kp.get("scores")
        if pts is None or scores is None or len(pts) < 91:
            return None

        pts_arr = np.asarray(pts, dtype=np.float64)
        sc_arr = np.asarray(scores, dtype=np.float64)

        # COCO-WholeBody 133 indices:
        # 59..64 = left eye (6 pts), 65..70 = right eye (6 pts), 71..82 = outer mouth (12 pts)
        le = pts_arr[59:65]
        re_ = pts_arr[65:71]
        mo = pts_arr[71:83]
        if float(np.mean(sc_arr[59:71])) < 0.25 or float(np.mean(sc_arr[71:83])) < 0.25:
            return None

        le_cx, le_cy = float(np.mean(le[:, 0])), float(np.mean(le[:, 1]))
        re_cx, re_cy = float(np.mean(re_[:, 0])), float(np.mean(re_[:, 1]))
        le_rx = max(4.0, float(np.max(le[:, 0]) - np.min(le[:, 0])) * 0.62)
        le_ry = max(3.0, float(np.max(le[:, 1]) - np.min(le[:, 1])) * 0.95)
        re_rx = max(4.0, float(np.max(re_[:, 0]) - np.min(re_[:, 0])) * 0.62)
        re_ry = max(3.0, float(np.max(re_[:, 1]) - np.min(re_[:, 1])) * 0.95)

        m_cx = float(np.mean(mo[:, 0]))
        m_cy = float(np.mean(mo[:, 1]))
        m_rx = max(6.0, float(np.max(mo[:, 0]) - np.min(mo[:, 0])) * 0.52)
        m_ry = max(3.0, float(np.max(mo[:, 1]) - np.min(mo[:, 1])) * 0.55)

        rgba = np.asarray(img, dtype=np.uint8)
        # Sample cheek skin slightly below left eye and outside mouth
        cheek_x = le_cx + (m_cx - le_cx) * 0.2
        cheek_y = le_cy + (m_cy - le_cy) * 0.55
        skin_hex = _median_rgb(rgba, cheek_x, cheek_y, r=7)
        lip_hex = _median_rgb(rgba, m_cx, m_cy, r=3)

        return {
            "backend": kp.get("backend", "dwpose-133"),
            "img_w": w,
            "img_h": h,
            "left_eye": {"x": round(le_cx / w, 5), "y": round(le_cy / h, 5), "rx": round(le_rx / w, 5), "ry": round(le_ry / h, 5)},
            "right_eye": {"x": round(re_cx / w, 5), "y": round(re_cy / h, 5), "rx": round(re_rx / w, 5), "ry": round(re_ry / h, 5)},
            "mouth": {"x": round(m_cx / w, 5), "y": round(m_cy / h, 5), "rx": round(m_rx / w, 5), "ry": round(m_ry / h, 5)},
            "skin_color": skin_hex,
            "lip_color": lip_hex,
        }
    except Exception:
        return None


def compute_speech_drive(
    wav_path: Path,
    words: list[dict[str, Any]],
    duration: float,
    *,
    fps: int = 24,
) -> list[dict[str, float]]:
    """Compute per-frame mouth openness & lip width driven by real WAV RMS + word timestamps."""
    n_frames = max(1, int(round(duration * fps)))
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32767.0
    except Exception:
        return [{"o": 0.0, "w": 1.0} for _ in range(n_frames)]

    if len(pcm) == 0:
        return [{"o": 0.0, "w": 1.0} for _ in range(n_frames)]

    # Per-frame RMS energy
    win = max(1, int(round(sr / fps)))
    rms = np.zeros(n_frames, dtype=np.float64)
    for f in range(n_frames):
        s0 = int(round((f / fps) * sr))
        s1 = min(len(pcm), s0 + win)
        if s1 > s0:
            rms[f] = float(np.sqrt(np.mean(pcm[s0:s1] ** 2)))

    # Normalize against 92nd percentile so loud syllables reach ~0.95 cleanly
    ref = float(np.percentile(rms[rms > 1e-4], 92)) if np.any(rms > 1e-4) else 0.1
    norm = np.clip(rms / max(ref, 1e-3), 0.0, 1.0)
    # Apply gentle 3-tap temporal smoothing
    if n_frames >= 3:
        smooth = np.convolve(norm, [0.22, 0.56, 0.22], mode="same")
    else:
        smooth = norm

    # Gate strictly by active word windows (+35ms lead/trail) so pauses close mouth cleanly
    active = np.zeros(n_frames, dtype=np.float64)
    for wd in words or ():
        st = max(0.0, float(wd.get("start", 0.0)) - 0.035)
        en = min(duration, float(wd.get("end", 0.0)) + 0.035)
        f0 = max(0, int(st * fps))
        f1 = min(n_frames, int(en * fps) + 1)
        active[f0:f1] = 1.0

    drive: list[dict[str, float]] = []
    for f in range(n_frames):
        t = f / fps
        val = float(smooth[f] * active[f])
        # Subtle mouth width modulation across syllables for natural variety
        wide = 0.88 + 0.24 * (0.5 + 0.5 * float(np.sin(t * 14.5 + f * 0.3))) if val > 0.08 else 1.0
        drive.append({"o": round(val if val >= 0.08 else 0.0, 3), "w": round(wide, 3)})
    return drive
