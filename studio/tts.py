"""Audio-First TTS synthesis with word-level timestamps (MiniMax speech-2.8-hd & Edge-TTS, sentence timing for macOS say)."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from motion.settings import render_env
import wave
from pathlib import Path
from typing import Any

import numpy as np
import requests

SAMPLE_RATE = 24000
MINIMAX_ENDPOINT = "https://api.minimax.cn/v1/t2a_v2"
MINIMAX_MODEL = "speech-2.8-hd"
MINIMAX_DEFAULT_VOICE = "male-qn-qingse"
MINIMAX_FEMALE_SWEET_VOICE = "female-tianmei"
MINIMAX_FEMALE_MATURE_VOICE = "female-chengshu"
EDGE_DEFAULT_VOICE = "zh-CN-XiaoyiNeural"

_FEMALE_VOICE_RE = re.compile(
    r"女声|女音|女配音|女旁白|女讲师|女老师|女主持|女生|女孩|少女|小姐姐|甜美|温柔女",
    re.I,
)
_MALE_VOICE_RE = re.compile(r"男声|男音|男配音|男旁白|男讲师|男主持|青年男", re.I)
_SWEET_VOICE_RE = re.compile(r"甜美|少女|可爱|Q版|萌系|童声|活泼", re.I)


def resolve_minimax_voice(topic: str, voice: str | None = None) -> str:
    """Pick an explicit voice or infer MiniMax female/male voice from topic cues."""
    if voice and str(voice).strip():
        return str(voice).strip()
    if topic and _FEMALE_VOICE_RE.search(topic) and not _MALE_VOICE_RE.search(topic):
        if _SWEET_VOICE_RE.search(topic):
            return MINIMAX_FEMALE_SWEET_VOICE
        return MINIMAX_FEMALE_MATURE_VOICE
    return MINIMAX_DEFAULT_VOICE


def _normalize_key(value: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", value).lower()


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _fade_edges(samples: np.ndarray, sample_rate: int = SAMPLE_RATE, ms: float = 12.0) -> np.ndarray:
    n = min(int(sample_rate * ms / 1000.0), len(samples) // 4)
    if n <= 1:
        return samples
    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float64)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _decode_audio_bytes(audio_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ], env=render_env(),
        input=audio_bytes,
        capture_output=True,
        timeout=45,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"FFmpeg audio decode failed: {proc.stderr.decode('utf-8', 'ignore')}")
    samples = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64)
    if len(samples) == 0 or not np.all(np.isfinite(samples)):
        raise RuntimeError("Decoded audio is empty or non-finite.")
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4:
        raise RuntimeError("Decoded audio is silent.")
    return _fade_edges(samples * (0.82 / peak), sample_rate)


def _read_minimax_stream(lines) -> tuple[bytes, list[dict[str, Any]]]:
    chunks = bytearray()
    segments: dict[int, dict[str, Any]] = {}
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        code = (event.get("base_resp") or {}).get("status_code", 0)
        if code != 0:
            msg = (event.get("base_resp") or {}).get("status_msg", "")
            raise RuntimeError(f"MiniMax synthesis failed (status={code}: {msg})")
        data = event.get("data") or {}
        subtitle = data.get("subtitle")
        if subtitle:
            segments[int(subtitle.get("text_begin", len(segments)))] = subtitle
        audio_hex = data.get("audio") or ""
        audio = bytes.fromhex(audio_hex) if audio_hex else b""
        if data.get("status") == 2:
            subtitles = data.get("subtitles") or [segments[k] for k in sorted(segments)]
            return (audio or bytes(chunks)), subtitles
        chunks.extend(audio)
    raise RuntimeError("Incomplete MiniMax audio stream.")


def synthesize_minimax(
    text: str,
    out_wav: Path,
    *,
    voice: str = MINIMAX_DEFAULT_VOICE,
    pad_head_s: float = 0.25,
    pad_tail_s: float = 0.45,
) -> dict[str, Any]:
    key = os.environ.get("MINIMAX_API_KEY", "").strip()
    if not key:
        raise RuntimeError("MINIMAX_API_KEY is not set.")

    payload = {
        "model": MINIMAX_MODEL,
        "text": text,
        "stream": True,
        "language_boost": "Chinese",
        "voice_setting": {"voice_id": voice, "speed": 1.0},
        "audio_setting": {"format": "mp3", "sample_rate": SAMPLE_RATE, "channel": 1},
        "subtitle_enable": True,
        "subtitle_type": "word",
    }
    try:
        with requests.post(
            MINIMAX_ENDPOINT,
            json=payload,
            headers={"Authorization": f"Bearer {key}"},
            stream=True,
            timeout=(10, 60),
            allow_redirects=False,
        ) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"MiniMax HTTP {resp.status_code}")
            audio_bytes, subtitles = _read_minimax_stream(resp.iter_lines())
    except requests.RequestException as exc:
        raise RuntimeError(f"MiniMax request failed: {exc}") from None

    raw_samples = _decode_audio_bytes(audio_bytes, SAMPLE_RATE)
    raw_duration = len(raw_samples) / SAMPLE_RATE

    head_samples = np.zeros(int(round(pad_head_s * SAMPLE_RATE)), dtype=np.float64)
    tail_samples = np.zeros(int(round(pad_tail_s * SAMPLE_RATE)), dtype=np.float64)
    padded = np.concatenate([head_samples, raw_samples, tail_samples])
    _write_wav(out_wav, padded, SAMPLE_RATE)

    words: list[dict[str, Any]] = []
    for sub in subtitles:
        for item in sub.get("timestamped_words") or ():
            w = str(item.get("word") or "")
            if not _normalize_key(w):
                continue
            start_s = pad_head_s + float(item["time_begin"]) / 1000.0
            end_s = pad_head_s + float(item["time_end"]) / 1000.0
            end_s = max(end_s, start_s + 0.04)
            words.append({"word": w, "start": round(start_s, 4), "end": round(end_s, 4)})

    if not words:
        raise RuntimeError("MiniMax returned no word timestamps.")

    total_duration = round(len(padded) / SAMPLE_RATE, 4)
    return {
        "engine": "minimax",
        "model": MINIMAX_MODEL,
        "voice": voice,
        "wav": str(out_wav),
        "sample_rate": SAMPLE_RATE,
        "duration": total_duration,
        "speech_duration": round(raw_duration, 4),
        "pad_head_s": pad_head_s,
        "pad_tail_s": pad_tail_s,
        "words": words,
        "cues": build_subtitle_cues(text, words, total_duration),
    }


async def _edge_synth_async(text: str, voice: str) -> tuple[bytes, list[dict[str, Any]]]:
    import edge_tts

    comm = edge_tts.Communicate(text, voice=voice, boundary="WordBoundary")
    audio = bytearray()
    words: list[dict[str, Any]] = []
    async for chunk in comm.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio.extend(chunk["data"])
        elif ctype == "WordBoundary":
            start_s = float(chunk["offset"]) / 1e7
            dur_s = float(chunk["duration"]) / 1e7
            words.append(
                {
                    "word": str(chunk["text"]),
                    "start": start_s,
                    "end": start_s + max(dur_s, 0.04),
                }
            )
    return bytes(audio), words


def synthesize_edge(
    text: str,
    out_wav: Path,
    *,
    voice: str = EDGE_DEFAULT_VOICE,
    pad_head_s: float = 0.25,
    pad_tail_s: float = 0.45,
) -> dict[str, Any]:
    audio_bytes, raw_words = asyncio.run(_edge_synth_async(text, voice))
    if not audio_bytes:
        raise RuntimeError("Edge-TTS returned empty audio.")
    raw_samples = _decode_audio_bytes(audio_bytes, SAMPLE_RATE)
    raw_duration = len(raw_samples) / SAMPLE_RATE

    head_samples = np.zeros(int(round(pad_head_s * SAMPLE_RATE)), dtype=np.float64)
    tail_samples = np.zeros(int(round(pad_tail_s * SAMPLE_RATE)), dtype=np.float64)
    padded = np.concatenate([head_samples, raw_samples, tail_samples])
    _write_wav(out_wav, padded, SAMPLE_RATE)

    words = [
        {
            "word": item["word"],
            "start": round(pad_head_s + item["start"], 4),
            "end": round(pad_head_s + item["end"], 4),
        }
        for item in raw_words
        if _normalize_key(item["word"])
    ]
    if not words:
        raise RuntimeError("Edge-TTS returned no word boundaries.")

    total_duration = round(len(padded) / SAMPLE_RATE, 4)
    return {
        "engine": "edge",
        "model": voice,
        "voice": voice,
        "wav": str(out_wav),
        "sample_rate": SAMPLE_RATE,
        "duration": total_duration,
        "speech_duration": round(raw_duration, 4),
        "pad_head_s": pad_head_s,
        "pad_tail_s": pad_tail_s,
        "words": words,
        "cues": build_subtitle_cues(text, words, total_duration),
    }


def system_voice(voice=None):
    from motion.settings import ModelKeys
    voice = voice or ModelKeys().get("SYSTEM_VOICE") or "Tingting"
    say = "/usr/bin/say"
    if not Path(say).is_file():
        raise RuntimeError("系统配音需要 macOS 的 say")
    voices = subprocess.run([say, "-v", "?"], capture_output=True, text=True,
                            check=True, env=render_env(), timeout=15).stdout
    if not any(item.startswith(voice + " ") for item in voices.splitlines()):
        raise ValueError(f"未安装系统语音 {voice}，请在 macOS 设置里安装或调整 SYSTEM_VOICE")
    return voice


def synthesize_system(lines: list[str], out_wav: Path, *, voice: str | None = None,
                      tail: float = .35) -> dict[str, Any]:
    """Use the installed macOS voice. Subtitle boundaries come from individual utterances."""
    import tempfile

    say = "/usr/bin/say"
    voice = system_voice(voice)
    head = .20
    pieces = [np.zeros(round(SAMPLE_RATE * head))]
    cues = []
    with tempfile.TemporaryDirectory() as folder:
        for n, line in enumerate(lines):
            if not line.strip() or "[[" in line or "]]" in line:
                raise ValueError("无效系统配音文本")
            path = Path(folder) / f"line-{n}.aiff"
            subprocess.run([say, "-v", voice, "-r", "178", "-o", str(path)],
                           input=line.encode("utf-8"), capture_output=True,
                           check=True, timeout=45, env=render_env())
            raw = _decode_audio_bytes(path.read_bytes())
            active = np.flatnonzero(np.abs(raw) > .005)
            clip = _fade_edges(raw[max(0, active[0] - 1200):active[-1] + 1600])
            start = sum(map(len, pieces)) / SAMPLE_RATE
            end = start + len(clip) / SAMPLE_RATE
            cues.append({"text": line, "start": round(start, 4), "end": round(end, 4)})
            pieces.extend([clip, np.zeros(round(SAMPLE_RATE * (tail if n == len(lines)-1 else .2)))])
    samples = np.concatenate(pieces)
    _write_wav(out_wav, samples)
    return {"engine": "system", "voice": voice, "model": "macOS say", "wav": str(out_wav),
            "sample_rate": SAMPLE_RATE, "duration": round(len(samples)/SAMPLE_RATE, 4),
            "cues": cues, "timing": "sentence",
            "words": [dict(word=c["text"], start=c["start"], end=c["end"]) for c in cues]}


def synthesize_shot_audio(
    text: str,
    out_wav: Path,
    *,
    engine: str = "minimax",
    voice: str | None = None,
) -> dict[str, Any]:
    if engine == "system":
        lines = [piece.strip() for piece in re.split(r"(?<=[。！？!?；])", text) if piece.strip()]
        if not lines:
            raise ValueError("系统配音缺少旁白")
        return synthesize_system(lines, out_wav, voice=voice)
    if engine == "minimax":
        return synthesize_minimax(text, out_wav, voice=voice or MINIMAX_DEFAULT_VOICE)
    if engine == "edge":
        return synthesize_edge(text, out_wav, voice=voice or EDGE_DEFAULT_VOICE)
    raise ValueError(f"Unsupported TTS engine: {engine!r}")


def build_subtitle_cues(
    narration: str,
    words: list[dict[str, Any]],
    total_duration: float,
    max_chars_per_cue: int = 20,
) -> list[dict[str, Any]]:
    """Split narration into readable subtitle clauses aligned to real word timestamps."""
    raw_clauses = [c.strip() for c in re.split(r"(?<=[，。！？；、,.!?;])", narration) if c.strip()]
    clauses: list[str] = []
    for clause in raw_clauses:
        if len(clause) <= max_chars_per_cue:
            clauses.append(clause)
        else:
            for i in range(0, len(clause), max_chars_per_cue):
                clauses.append(clause[i : i + max_chars_per_cue])
    if not clauses:
        return [{"text": narration.strip(), "start": 0.0, "end": round(total_duration, 4)}]

    # Build character -> word index mapping over normalized word stream
    char_spans: list[tuple[float, float]] = []
    for w in words:
        norm = _normalize_key(w["word"])
        if not norm:
            continue
        dur = max(w["end"] - w["start"], 0.04)
        step = dur / len(norm)
        for i in range(len(norm)):
            char_spans.append((w["start"] + i * step, w["start"] + (i + 1) * step))

    if not char_spans:
        return [{"text": narration.strip(), "start": 0.0, "end": round(total_duration, 4)}]

    cues: list[dict[str, Any]] = []
    cursor = 0
    total_chars = len(char_spans)
    for idx, clause in enumerate(clauses):
        norm_len = len(_normalize_key(clause))
        if norm_len == 0:
            continue
        start_idx = min(cursor, total_chars - 1)
        end_idx = min(cursor + norm_len - 1, total_chars - 1)
        cursor += norm_len
        start_t = char_spans[start_idx][0]
        end_t = char_spans[end_idx][1]
        if idx == len(clauses) - 1:
            end_t = max(end_t, min(total_duration - 0.1, end_t + 0.25))
        cues.append(
            {
                "text": clause,
                "start": round(start_t, 4),
                "end": round(max(end_t, start_t + 0.2), 4),
            }
        )
    return cues or [{"text": narration.strip(), "start": 0.0, "end": round(total_duration, 4)}]


def resolve_word_anchors(
    anchor_words: list[str],
    words: list[dict[str, Any]],
    duration: float,
) -> dict[str, dict[str, float]]:
    """Resolve requested anchor words against actual word timestamps (substring match)."""
    if not words:
        return {}

    joined_chars: list[str] = []
    char_times: list[tuple[float, float]] = []
    for w in words:
        norm = _normalize_key(w["word"])
        if not norm:
            continue
        dur = max(w["end"] - w["start"], 0.04)
        step = dur / len(norm)
        for i, ch in enumerate(norm):
            joined_chars.append(ch)
            char_times.append((w["start"] + i * step, w["start"] + (i + 1) * step))

    haystack = "".join(joined_chars)
    resolved: dict[str, dict[str, float]] = {}
    for raw_anchor in anchor_words:
        key = str(raw_anchor).strip()
        needle = _normalize_key(key)
        if not needle:
            continue
        pos = haystack.find(needle)
        if pos >= 0:
            start_t = char_times[pos][0]
            end_t = char_times[min(pos + len(needle) - 1, len(char_times) - 1)][1]
            resolved[key] = {
                "start": round(start_t, 4),
                "end": round(max(end_t, start_t + 0.08), 4),
            }
        else:
            # Deterministic fallback: anchor evenly if model paraphrased slightly
            resolved[key] = {
                "start": round(min(0.4, duration * 0.15), 4),
                "end": round(min(duration * 0.5, duration), 4),
            }
    return resolved


def concat_wavs(wav_paths: list[Path], out_wav: Path, sample_rate: int = SAMPLE_RATE) -> float:
    """Concatenate per-shot mono 24kHz WAV files into a single master track."""
    segments: list[np.ndarray] = []
    for p in wav_paths:
        with wave.open(str(p), "rb") as wf:
            if wf.getframerate() != sample_rate or wf.getnchannels() != 1:
                raise ValueError(f"Unexpected WAV format in {p}")
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            segments.append(pcm.astype(np.float64) / 32767.0)
    if not segments:
        raise ValueError("No WAV segments to concatenate.")
    combined = np.concatenate(segments)
    _write_wav(out_wav, combined, sample_rate)
    return round(len(combined) / sample_rate, 4)
