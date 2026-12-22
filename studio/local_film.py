"""Local rendering of cloud-planned photo and gait films. Generated strings stay data, never executable code."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
from motion.settings import render_env
import time

from PIL import Image, ImageOps

from . import llm, photo_storyboard
from .film_inputs import prepare_input
from .eye_focus import locate, wants_eye
from .tts import synthesize_system, synthesize_shot_audio, resolve_minimax_voice, concat_wavs


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def _asset(path, topic):
    with Image.open(path) as src:
        oriented = ImageOps.exif_transpose(src)
        im = oriented.convert("RGB")
    w, h = im.size
    if min(w, h) < 33 or w*h > 48_000_000:
        raise ValueError("本地图片短边需至少 33 像素，总像素不超过 4800 万")
    focus = {"x": w/2, "y": h/2, "hx": w/2, "hy": h/2, "radius": min(w, h)/22, "method": "center"}
    if wants_eye(topic):
        focus = locate(im, topic)
        if not focus:
            raise ValueError("无法可靠定位眼睛和高光，已停止本地特写")
    grid = 31
    x = min(max(0, int(focus["hx"]) - grid//2), w-grid)
    y = min(max(0, int(focus["hy"]) - grid//2), h-grid)
    patch = im.crop((x, y, x+grid, y+grid))
    pixels = ["#%02x%02x%02x" % rgb for rgb in (patch.get_flattened_data() if hasattr(patch, "get_flattened_data") else patch.getdata())]
    # Source and CSS pixel coordinates must agree even for EXIF-rotated phone images.
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=97, subsampling=0)
    return {"src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
            "width": w, "height": h, "focus": focus, "patch": {"x": x, "y": y, "size": grid},
            "pixels": pixels}


def _speak(work, board, fps, voice, report, engine="system"):
    audio = work / "audio"
    audio.mkdir(exist_ok=True)
    tracks, shots = [], []
    clock = 0
    for index, scene in enumerate(board["shots"]):
        name = {"system":"系统", "edge":"Edge-TTS", "minimax":"MiniMax"}[engine]
        report(34 + int(20*index/len(board["shots"])), f"{name}配音 · 第 {index+1} 镜")
        sid = f"s{index+1:02}"
        wav = audio / f"{sid}.wav"
        if engine == "system":
            info = synthesize_system(scene["lines"], wav, voice=voice,
                                     tail=1.35 if index+1 == len(board["shots"]) else .35)
        else:
            info = synthesize_shot_audio("".join(scene["lines"]), wav, engine=engine, voice=voice)
        tracks.append(wav)
        shots.append({"id": sid, "camera": scene["camera"], "title": scene["title"],
                      "narration": "".join(scene["lines"]), "start_s": round(clock, 4),
                      "duration": info["duration"], "cues": info["cues"], "voice": info["voice"]})
        clock += info["duration"]
    total = concat_wavs(tracks, audio / "master.wav")
    return {"title": board["title"], "shots": shots, "fps": fps, "total_duration": total,
            "total_frames": math.ceil(total * fps)}


def _check_film(path, timeline):
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)], env=render_env(),
                           capture_output=True, check=True, timeout=30)
    streams = {s["codec_type"]: s for s in json.loads(probe.stdout)["streams"]}
    video, sound = streams["video"], streams["audio"]
    if (int(video["nb_frames"]) != timeline["total_frames"]
            or abs(float(video["duration"]) - float(sound["duration"])) > 1/timeline["fps"] + .05):
        raise RuntimeError("本地导出视频帧数或音视频时长异常")
    return {k: v["codec_name"] for k, v in streams.items()}


def generate(topic, out_mp4, *, image_path, fps, shot_count, voice, report, resume=False,
             image_mode="original", tts_engine="system"):
    from .pipeline import _run_node_json

    if not image_path or image_mode not in ("original", "auto_stride"):
        raise ValueError("原图运镜和自动步态需要参考图片")
    if not 12 <= fps <= 30 or (shot_count is not None and not 1 <= shot_count <= 6):
        raise ValueError("原图运镜和自动步态支持 12 至 30 fps、1 至 6 镜")
    out_mp4 = Path(out_mp4).resolve()
    work = out_mp4.parent
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    source = hashlib.sha256(image_path.read_bytes()).hexdigest()
    spec = {"topic": topic, "input_sha256": source, "shot_count": shot_count, "model": llm.MODEL_ID,
            "image_mode": image_mode, "tts": tts_engine}
    cache = work / "local-plan.json"
    saved = json.loads(cache.read_text(encoding="utf8")) if resume and cache.is_file() else {}
    reuse = saved.get("request") == spec
    if reuse:
        report(30, "恢复已完成的分镜和素材")
        board, receipt = saved["storyboard"], saved["receipt"]
        if receipt["actual_model"] != llm.MODEL_ID:
            raise ValueError("分镜的模型记录不匹配")
        tracks = saved["tracks"]
    else:
        tracks = prepare_input(image_path, topic, image_mode, work / "assets", report)
        report(8, "OpenRouter · 规划分镜")
        board, receipt = photo_storyboard.plan(topic, image_path, shot_count, stride=image_mode == "auto_stride")
        _write(cache, {"request": spec, "storyboard": board, "receipt": receipt,
                       "strategy": image_mode, "tracks": tracks})
    t1 = time.monotonic()
    asset = None if tracks.get("rig") else _asset(image_path, topic)
    if tts_engine == "minimax":
        voice = resolve_minimax_voice(topic, voice)
    timeline = _speak(work, board, fps, voice, report, tts_engine)
    _write(work / "timeline.json", timeline)
    t2 = time.monotonic()
    report(55, "本地合成 · 准备镜头")
    temp = out_mp4.with_suffix(".rendering.mp4")

    def on_progress(evt):
        report(55 + round(42*evt["frame"]/timeline["total_frames"]),
               f"本地合成 · {evt['frame']} / {timeline['total_frames']} 帧")

    _run_node_json("local_film.mjs", {"asset": asset, "timeline": timeline, "output": str(temp),
                   "motion": tracks if tracks.get("rig") else None,
                   "audio": str(work / "audio" / "master.wav")}, timeout=600, on_progress=on_progress)
    codecs = _check_film(temp, timeline)
    t3 = time.monotonic()
    evidence = {"topic": topic, "mode": "photo",
                **receipt, "provider": "openrouter", "resumed_plan": reuse, "asset_calls": tracks.get("sources", []),
                "auto_stride": tracks.get("binding"), "input_sha256": source,
                "asset": {k: v for k, v in asset.items() if k != "src"} if asset else None,
                "image_mode": image_mode, "requested_image_mode": image_mode,
                "cloud_consent": True,
                "tts": tts_engine, "tts_engine": tts_engine, "voice": timeline["shots"][0]["voice"],
                "timing": "sentence" if tts_engine == "system" else "word",
                "fps": fps, "total_duration": timeline["total_duration"], "codecs": codecs,
                "total_frames": timeline["total_frames"], "mp4_sha256": hashlib.sha256(temp.read_bytes()).hexdigest(),
                "stage_seconds": {"plan": round(t1-t0, 2), "audio_assets": round(t2-t1, 2),
                                  "render": round(t3-t2, 2)}}
    temp.replace(out_mp4)
    _write(work / "evidence.json", evidence)
    report(100, "本地合成完成")
    return evidence
