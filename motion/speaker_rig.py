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


def _speech_energy(pcm, sr, words, duration, fps):
    n_frames = max(1, round(duration * fps))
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

    return smooth * active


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

    energy = _speech_energy(pcm, sr, words, duration, fps)
    drive: list[dict[str, float]] = []
    for f in range(n_frames):
        t = f / fps
        val = float(energy[f])
        # Subtle mouth width modulation across syllables for natural variety
        wide = 0.88 + 0.24 * (0.5 + 0.5 * float(np.sin(t * 14.5 + f * 0.3))) if val > 0.08 else 1.0
        drive.append({"o": round(val if val >= 0.08 else 0.0, 3), "w": round(wide, 3)})
    return drive


def portrait_speech_drive(wav_path: Path, words: list[dict[str, Any]], duration: float,
                          *, fps: int = 30) -> list[dict[str, float]]:
    """Sample normalized lip opening, rounding and brow emphasis on the final film clock.

    Low-frequency concentration approximates rounding. This is an acoustic cue,
    not phoneme recognition. No audio or transcript is needed by the SVG renderer.
    """
    if fps <= 0 or duration <= 0 or not words:
        raise ValueError("配音缺少有效时间轴")
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError("配音需要单声道 16 位 PCM")
        sr = wf.getframerate()
        # Shot manifests round seconds to four places. Allow that precision loss only.
        if wf.getnframes() > round((duration + .00005) * sr):
            raise ValueError("配音超过影片长度")
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(float) / 32768
    energy = _speech_energy(pcm, sr, words, duration, fps)
    count = len(energy)
    if energy.max() < .08:
        raise ValueError("配音与词时间轴没有有效的语音重叠")

    # Estimate a mouth shape from the voice spectrum, softening bright sibilants.
    window = np.hanning(max(4, round(sr / fps)))
    freq = np.fft.rfftfreq(len(window), 1 / sr)
    rounded = np.zeros(count)
    for i in np.flatnonzero(energy >= .08):
        start = round(i * sr / fps)
        chunk = pcm[start:start + len(window)]
        if len(chunk) < len(window):
            continue
        power = np.abs(np.fft.rfft(chunk * window)) ** 2
        total = power.sum() + 1e-12
        rounded[i] = np.clip((power[freq < 900].sum() / total - .45) * 2, 0, 1)
        energy[i] *= 1 - .7 * power[freq > 3500].sum() / total

    # The jaw follows syllables. Brows follow longer stresses, never each audio peak.
    opening = np.clip((energy - .075) / .88, 0, 1) ** .72
    rounded = np.convolve(np.pad(rounded, 1), [.25, .5, .25], mode="valid")
    radius = max(1, round(.18 * fps))
    kernel = np.hanning(2 * radius + 1)
    accent = np.convolve(np.pad(opening, radius), kernel / kernel.sum(), mode="valid")
    return [dict(open=round(float(o), 3), round=round(float(r * min(1, 3 * o)), 3),
                 accent=round(float(a), 3)) for o, r, a in zip(opening, rounded, accent)]


def portrait_timeline_drive(wav_path: Path, shots: list[dict[str, Any]], duration: float,
                            *, fps: int) -> list[dict[str, float]]:
    """Align local word times to the mixed WAV once, without rounding each cut to a frame."""
    words = []
    previous = 0.0
    for shot in shots:
        start, length = float(shot["start_s"]), float(shot["duration"])
        if not (previous - .001 <= start < start + length <= duration + .001):
            raise ValueError("讲解员镜头时间轴与音频不一致")
        previous = start + length
        boundaries = shot.get("words")
        if not boundaries:
            raise ValueError("讲解员配音缺少逐词时间戳")
        for word in boundaries:
            a, b = float(word["start"]), float(word["end"])
            if not 0 <= a < b or a >= length:
                raise ValueError("讲解员词时间戳越界")
            words.append({"start": start+a, "end": start+min(b, length)})
    with wave.open(str(wav_path), "rb") as source:
        if abs(source.getnframes()/source.getframerate() - duration) > .000051:
            raise ValueError("讲解员音频长度与成片不一致")
    drive = portrait_speech_drive(wav_path, words, duration, fps=fps)
    for shot in shots:
        first = int(shot["start_s"] * fps)
        last = round((shot["start_s"] + shot["duration"]) * fps)
        if not any(p["open"] for p in drive[first:last]):
            raise ValueError("讲解员分镜配音与词时间轴没有有效重叠")
    return drive
