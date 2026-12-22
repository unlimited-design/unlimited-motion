"""Open Motion Studio HTTP service for generation, playback, editing and rig previews."""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
import json
import mimetypes
from pathlib import Path
import re
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import uuid

from motion.settings import load_env
from motion.astra_route import PROVIDER, VISION_PROVIDER
from .pipeline import edit_existing_run, run_pipeline
from .generation_options import Choices
from .cloud_config import CLOUD_FIELDS, configured

PKG_DIR = Path(__file__).resolve().parent
STATIC_DIR = PKG_DIR / "static"
RUNS_ROOT = (PKG_DIR.parent / "runs" / "open_motion").resolve()

_IMAGE_ROUTES = ("/api/svg-motion", "/api/svg-motion/preflight", "/api/creative", "/api/creative/preflight")
_RIG_LOCK = threading.Lock()
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_FILE = RUNS_ROOT / "studio_jobs" / "jobs.json"


def _select_jobs(query: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Snapshot only requested jobs under the lock, before any filesystem lookups."""
    params = parse_qs(query, keep_blank_values=True)
    if "ids" in params:
        if len(params["ids"]) != 1 or params.keys() & {"page", "page_size", "focus_id"}:
            raise ValueError("请单独使用 ids 查询任务")
        ids = list(dict.fromkeys(filter(None, params["ids"][0].split(","))))
        if len(ids) > 100:
            raise ValueError("一次最多查询 100 条任务")
        with _JOBS_LOCK:
            return [dict(_JOBS[key]) for key in ids if key in _JOBS], {}

    if not params.keys() & {"page", "page_size", "focus_id"}:
        # Older command-line clients expect the complete newest-first list.
        with _JOBS_LOCK:
            return [dict(_JOBS[key]) for key in _JOBS.__reversed__()], {}

    def positive_int(name: str, default: int) -> int:
        values = params.get(name, [str(default)])
        if len(values) != 1 or not re.fullmatch(r"[1-9][0-9]{0,8}", values[0]):
            raise ValueError(f"{name} 必须是正整数")
        return int(values[0])

    page = positive_int("page", 1)
    size = positive_int("page_size", 10)
    if size > 100:
        raise ValueError("page_size 最大为 100")
    focus = params.get("focus_id", [""])[0]
    with _JOBS_LOCK:
        total = len(_JOBS)
        pages = max(1, (total + size - 1) // size)
        if focus and focus in _JOBS:
            index = next(i for i, key in enumerate(_JOBS.__reversed__()) if key == focus)
            page = index // size + 1
        page = min(page, pages)
        start = (page - 1) * size
        keys = islice(_JOBS.__reversed__(), start, start + size)
        jobs = [dict(_JOBS[key]) for key in keys]
    return jobs, {"page": page, "page_size": size, "total": total, "pages": pages}


def _save_jobs_unlocked() -> None:
    try:
        _JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _JOBS_FILE.write_text(json.dumps(list(_JOBS.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _delete_queue_entry(job_id):
    """Remove only the queue entry, preserving all run files and active workers."""
    with _JOBS_LOCK:
        if not isinstance(job_id, str) or job_id not in _JOBS:
            raise ValueError("任务已移除或不存在")
        remaining = [job for key, job in _JOBS.items() if key != job_id]
        tmp = _JOBS_FILE.with_suffix(".delete.tmp")
        tmp.write_text(json.dumps(remaining, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(_JOBS_FILE)
        del _JOBS[job_id]


def _load_persisted_jobs() -> None:
    if not _JOBS_FILE.is_file():
        return
    try:
        items = json.loads(_JOBS_FILE.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            return
        with _JOBS_LOCK:
            for item in items:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                if item.get("status") == "running":
                    item["status"] = "awaiting-review" if item.get("review_version") else "failed"
                    item["error"] = "工作台服务重启导致该任务中断，请重新提交"
                _JOBS[item["id"]] = item
            _save_jobs_unlocked()
    except Exception:
        pass


def _safe_rel_path(target: Path) -> str | None:
    try:
        return str(target.resolve().relative_to(RUNS_ROOT.resolve())).replace("\\", "/")
    except Exception:
        return None


_MEDIA_LOCK = threading.Lock()


def _move_video(url: str, restore: bool = False) -> None:
    if not isinstance(url, str) or not url.startswith("/media/"):
        raise ValueError("无效视频地址")
    path = RUNS_ROOT.resolve() / url[7:]
    if (path.name not in ("film.mp4", "film.webm") or path.resolve() != path
            or _safe_rel_path(path) != url[7:] or not (path.parent / "evidence.json").is_file()):
        raise ValueError("仅支持已完成的工作台视频")
    trash = path.with_name(f".{path.name}.deleted")
    src, dst = (trash, path) if restore else (path, trash)
    with _MEDIA_LOCK, _JOBS_LOCK:
        if any(j.get("status") == "running" and j.get("out_mp4") == str(path)
               for j in _JOBS.values()):
            raise ValueError("视频正在生成")
        if src.is_symlink() or not src.is_file() or dst.exists() or dst.is_symlink():
            raise ValueError("视频状态已变化，请刷新页面")
        src.rename(dst)


def _visible_video(item):
    url = item.get("mp4_url")
    if url and url.startswith("/media/"):
        path = RUNS_ROOT.resolve() / url[7:]
        if not path.exists() and path.with_name(f".{path.name}.deleted").is_file():
            return dict(item, mp4_url=None, status="已删除")
    return item


def _vector_preview(job, local):
    if not job or job.get("status") == "已删除":
        return None
    folder = RUNS_ROOT / "studio_jobs" / job["id"]
    if job.get("kind") == "svg-motion" and local:
        # Keep uploaded SVG source private. Show only the existing raster proof.
        path = folder / "preview.png"
    elif job.get("kind") == "generate" and job.get("image_mode") in ("unlimited_svg", "illustrate_svg"):
        path = folder / "assets" / "subject.unlimited.svg"
    else:
        return None
    if path.is_file() and path.stat().st_size and path.resolve().is_relative_to(RUNS_ROOT.resolve()):
        return path
    return None


def _scan_runs() -> list[dict[str, Any]]:
    if not RUNS_ROOT.exists():
        return []
    records: list[dict[str, Any]] = []
    for mp4 in sorted((p for p in RUNS_ROOT.rglob("film.*") if p.name in ("film.mp4", "film.webm")), key=lambda p: p.stat().st_mtime, reverse=True):
        run_dir = mp4.parent
        rel_dir = _safe_rel_path(run_dir)
        rel_mp4 = _safe_rel_path(mp4)
        if not rel_dir or not rel_mp4:
            continue
        ev_path = run_dir / "evidence.json"
        tl_path = run_dir / "timeline.json"
        # Skip in-progress MP4s that have not finished FFmpeg muxing & evidence write
        if not ev_path.is_file():
            continue
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        tl = json.loads(tl_path.read_text(encoding="utf-8")) if tl_path.is_file() else {}

        shots = []
        for s in tl.get("shots") or []:
            shots.append(
                {
                    "id": s.get("id"),
                    "title": s.get("title", ""),
                    "narration": s.get("narration", ""),
                    "start_s": s.get("start_s", 0),
                    "duration": s.get("duration", 0),
                }
            )

        records.append(
            {
                "id": rel_dir,
                "run_dir": rel_dir,
                "title": tl.get("title") or (ev.get("topic") if ev.get("mode") in ("svg-motion", "creative") else None) or rel_dir,
                "topic": ev.get("topic") or tl.get("topic") or "",
                "genre": tl.get("genre") or "science",
                "mode": ev.get("mode", "generate"),
                "driver": (ev.get("settings") or {}).get("driver"),
                "planner": (ev.get("settings") or {}).get("planner"),
                "image_mode": ev.get("image_mode") or "none",
                "shared_base_used": bool(ev.get("shared_base_used")),
                "duration": ev.get("total_duration") or tl.get("total_duration") or 0,
                "fps": ev.get("fps") or tl.get("fps") or 24,
                "frames": ev.get("total_frames") or 0,
                "mp4_url": f"/media/{rel_mp4}",
                "mp4_size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
                "mp4_sha256": (ev.get("mp4_sha256") or "")[:12],
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(mp4.stat().st_mtime)),
                "shots": shots,
                "qa_summary": ev.get("qa_summary") or [],
            }
        )
    return records


def _svg_stage_pct(stage: str) -> int:
    s = str(stage or "")
    if not s or "准备素材" in s:
        return 8
    if "生成插画" in s:
        return 22
    if "千帆" in s and "重试" in s:
        return 46
    if "准备 SVG" in s:
        return 36
    if "清理 SVG" in s:
        return 54
    if "等待动效渲染" in s:
        return 62
    if "图层识别" in s:
        return 58
    if "朝向" in s or "绑定骨骼" in s or "图层编排" in s or "预设动作" in s:
        return 74
    if "图层版" in s:
        return 85
    if "合成双路对比" in s:
        return 94
    if s == "已完成":
        return 100
    return 50


def _infer_disk_progress(job_dir: Path, kind: str) -> tuple[int, str] | None:
    if not job_dir.is_dir():
        return None
    if (job_dir / "film.mp4").is_file() or (job_dir / "film.webm").is_file():
        return 99, "正在封装导出成片"
    if (job_dir / "timeline.json").is_file():
        return 82, "阶段 4/4 · 浏览器逐帧渲染中"
    sb_path = job_dir / "storyboard.json"
    if sb_path.is_file():
        try:
            sb = json.loads(sb_path.read_text(encoding="utf-8"))
            total_shots = max(1, len(sb.get("shots") or []))
        except Exception:
            total_shots = 4
        shots_dir = job_dir / "shots"
        done_js = [
            p for p in (shots_dir.glob("shot_*.js") if shots_dir.is_dir() else [])
            if ".attempt_" not in p.name and ".before_edit" not in p.name
        ]
        if done_js or (shots_dir / "shared_base.js").is_file():
            n_done = min(total_shots, len(done_js))
            pct = 45 + int(28 * n_done / total_shots)
            return pct, f"阶段 3/4 · 生成镜头代码 ({n_done}/{total_shots} 完成)"
        if (job_dir / "audio" / "master.wav").is_file():
            return 40, "阶段 3/4 · 准备生成镜头代码"
        wavs = list((job_dir / "audio").glob("shot_*.wav")) if (job_dir / "audio").is_dir() else []
        return 25 + int(12 * min(total_shots, len(wavs)) / total_shots), f"阶段 2/4 · 合成配音与时间轴 ({len(wavs)}/{total_shots} 镜)"
    if (job_dir / "assets").is_dir() and any((job_dir / "assets").iterdir()):
        return 15, "阶段 1/4 · AI 规划分镜脚本"
    return (10, "准备任务与素材") if kind != "edit" else (20, "精修镜头代码中")


def _enrich_job_timing(item: dict[str, Any]) -> dict[str, Any]:
    """Ensure created_at is populated (falling back to film/dir mtime) and compute live elapsed_s & progress."""
    job_id = str(item.get("id") or "")
    job_dir = RUNS_ROOT / "studio_jobs" / job_id if job_id else None
    created = str(item.get("created_at") or "").strip()
    if not created:
        probe = None
        if job_dir and (job_dir / "film.mp4").is_file():
            probe = job_dir / "film.mp4"
        elif job_dir and job_dir.is_dir():
            probe = job_dir
        if probe is not None:
            try:
                item["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(probe.stat().st_mtime))
            except OSError:
                pass
    started_ts = item.get("started_ts")
    if item.get("status") == "running" and isinstance(started_ts, (int, float)):
        item["elapsed_s"] = round(max(0.0, time.time() - started_ts), 1)
    elif item.get("elapsed_s") is None and isinstance(started_ts, (int, float)) and isinstance(item.get("finished_ts"), (int, float)):
        item["elapsed_s"] = round(max(0.0, item["finished_ts"] - started_ts), 1)

    if item.get("status") == "running":
        if item.get("progress_pct") is None:
            if item.get("kind") == "svg-motion" and item.get("stage"):
                item["progress_pct"] = _svg_stage_pct(str(item["stage"]))
            elif job_dir is not None:
                inferred = _infer_disk_progress(job_dir, str(item.get("kind") or "generate"))
                if inferred is not None:
                    item["progress_pct"], item["stage"] = inferred
    elif item.get("status") == "ok":
        item["progress_pct"] = 100
    return item


def _start_svg_job(body, *, creative_mode=False, portrait=None):
    if portrait is not None:
        from . import paper_portrait as creative

        cfg, raw = portrait
    elif creative_mode:
        from . import creative

        cfg, raw = creative.validate(body)
    else:
        from . import svg_task

        cfg = svg_task.validate(body)
    job_id = ("creative-" if creative_mode else "svg-") + uuid.uuid4().hex[:12]
    folder = RUNS_ROOT / "studio_jobs" / job_id
    folder.mkdir(parents=True)
    started_ts = time.time()
    job = dict(id=job_id, kind="creative" if creative_mode else "svg-motion", status="running",
               topic=cfg.get("preset_label") or body["topic"],
               created_at=time.strftime("%Y-%m-%d %H:%M:%S"), started_ts=started_ts,
               image_mode=cfg["engine"], settings=cfg)

    def update(**fields):
        with _JOBS_LOCK:
            if job_id not in _JOBS:
                return
            job.update(fields)
            _save_jobs_unlocked()

    def worker():
        try:
            if creative_mode:
                film, ev = creative.run(
                    job["topic"], raw, cfg, folder,
                    lambda stage, pct: update(stage=stage, progress_pct=pct),
                )
                update(actual_model=ev["model"]["actual_model"])
            else:
                film, ev = svg_task.run(
                    body,
                    cfg,
                    folder,
                    lambda stage: update(stage=stage, progress_pct=_svg_stage_pct(stage)),
                )
            done_ts = time.time()
            if not creative_mode and cfg.get("planner") == "agent":
                if film is None:
                    update(status="awaiting-review", stage="等待确认", review_version=ev["version"],
                           direction=ev["direction"], progress_pct=100, elapsed_s=round(done_ts-started_ts, 1))
                    return
                update(review_version=ev["version"], direction=ev["direction"])
            update(status="ok", stage="已完成", progress_pct=100, out_mp4=str(film),
                   mp4_url="/media/" + _safe_rel_path(film), duration=ev["total_duration"],
                   finished_ts=done_ts, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   elapsed_s=round(max(0.0, done_ts - started_ts), 1))
        except Exception as exc:
            done_ts = time.time()
            update(status="failed", error=_safe_error(exc),
                   finished_ts=done_ts, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   elapsed_s=round(max(0.0, done_ts - started_ts), 1))

    with _JOBS_LOCK:
        job["stage"] = "准备素材"
        job["progress_pct"] = 8
        _JOBS[job_id] = job
        _save_jobs_unlocked()
    threading.Thread(target=worker, daemon=True).start()
    # Keep a live reference server-side for idempotent portrait submissions.
    return job if portrait is not None else job.copy()


def _agent_continue(key, body):
    from . import agent_workflow as flow, agent_director
    action = body.get("action")
    if action not in ("check", "approve"):
        raise ValueError("请选择重新检查或确认出片")
    feedback = body.get("feedback", "")
    if not isinstance(feedback, str) or len(feedback) > 2000:
        raise ValueError("请使用 2000 字以内的修改意见")
    feedback = feedback.strip()
    rig, take = body.get("rig"), body.get("take")
    if action == "approve":
        if feedback or rig is not None or take is not None:
            raise ValueError("改动后请先重新检查")
    elif feedback:
        if take is not None:
            raise ValueError("请分开提交动作文件和文字修改")
        if body.get("cloud_consent") is not True or body.get("approved_services") != ["agent-revise"]:
            raise ValueError("请授权本次文字修改")
        errors = agent_director.prerequisites()
        if errors:
            raise ValueError("。".join(errors))
    elif rig is None and take is None:
        raise ValueError("请上传 rig.json、take.json 或填写修改意见")

    folder = RUNS_ROOT / "studio_jobs" / key
    version = body.get("version")
    with _JOBS_LOCK:
        job = _JOBS.get(key)
        if (not job or job.get("settings", {}).get("planner") != "agent"
                or job["status"] != "awaiting-review" or type(version) is not int
                or version != job.get("review_version")):
            raise ValueError("版本已变化或任务处理中，请刷新后查看当前预览")
        job.update(status="running", stage="正在出片" if action == "approve" else "准备检查",
                   error="", progress_pct=8, started_ts=time.time())
        _save_jobs_unlocked()
        snapshot = dict(job)

    def update(**fields):
        with _JOBS_LOCK:
            if _JOBS.get(key) is job:
                job.update(fields)
                _save_jobs_unlocked()

    def worker():
        try:
            if action == "approve":
                movie, ev = flow.publish(folder, job["settings"], job["topic"], version, approve=True)
                now = time.time()
                update(status="ok", stage="已完成", progress_pct=100, out_mp4=str(movie),
                       mp4_url="/media/" + _safe_rel_path(movie), duration=ev["total_duration"],
                       finished_ts=now, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                       elapsed_s=round(now-job["started_ts"], 1))
            else:
                _, ev = flow.preview(folder, job["settings"], job["topic"], lambda s: update(stage=s),
                                     version=version+1, feedback=feedback, rig=rig, take=take)
                update(status="awaiting-review", review_version=ev["version"], direction=ev["direction"],
                       stage="等待确认", progress_pct=100, elapsed_s=round(time.time()-job["started_ts"], 1))
        except Exception as exc:
            update(status="awaiting-review", stage="保留上一次预览", error=_safe_error(exc))

    threading.Thread(target=worker, daemon=True).start()
    return snapshot


def _agent_asset(key, version, name):
    from .agent_workflow import FILES, version_dir
    if name not in FILES or not re.fullmatch(r"svg-[a-f0-9]{12}", key):
        return
    with _JOBS_LOCK:
        job = _JOBS.get(key)
        if (not job or job.get("settings", {}).get("planner") != "agent"
                or not 1 <= version <= job.get("review_version", 0)):
            return
    path = version_dir(RUNS_ROOT.resolve() / "studio_jobs" / key, version) / name
    if path.resolve() == path and path.is_file():
        return path


def _job_image(job):
    folder = RUNS_ROOT / "studio_jobs" / job["id"]
    if "image_name" in job:
        if not job["image_name"]:
            return None
        path = folder / job["image_name"]
        if not path.is_file():
            raise ValueError("任务原图已丢失，不能续跑")
        return path
    return next((p for p in sorted(folder.iterdir())
                 if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".svg")), None)


def _preflight(body):
    if body.get("resume_id"):
        with _JOBS_LOCK:
            job = _JOBS.get(str(body["resume_id"]))
            if not job or job["kind"] != "generate":
                raise ValueError("未找到可续跑的常规任务")
            options = Choices.parse(job, _job_image(job) is not None)
    elif body.get("edit"):
        options = Choices.for_edit(body)
        return options.preflight()
    else:
        options = Choices.parse(body, body.get("has_image") is True)
    return options.preflight()


def _start_generate_job(body: dict[str, Any]) -> dict[str, Any]:
    topic = str(body.get("topic") or "").strip()
    if not topic:
        raise ValueError("topic is required")

    options = Choices.parse(body, bool(body.get("image_b64")))
    provider, image_mode, tts_engine = options.provider, options.image_mode, options.tts
    if options.has_image and not str(body.get("image_name") or "upload.png").lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        raise ValueError("常规生成只接受 JPG、PNG 或 WebP")
    scopes, image_consent = options.authorize(body)
    job_id = f"job-{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"
    job_dir = RUNS_ROOT / "studio_jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = job_dir / "film.mp4"

    image_path: Path | None = None
    if body.get("image_b64"):
        raw_b64 = str(body["image_b64"])
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        img_name = re.sub(r"[^a-zA-Z0-9._-]", "_", str(body.get("image_name") or "upload.png"))
        image_path = job_dir / img_name
        image_path.write_bytes(base64.b64decode(raw_b64))

    shots_raw = body.get("shots")
    shot_count = int(shots_raw) if shots_raw not in (None, "", 0, "0") else None
    fps = int(body.get("fps") or 24)
    run_l3 = bool(body.get("l3_audit"))

    started_ts = time.time()
    job = {
        "id": job_id,
        "kind": "generate",
        "topic": topic,
        "image_mode": image_mode,
        "tts": tts_engine,
        "l3_audit": run_l3,
        "services": scopes,
        "provider": provider,
        "fps": fps,
        "shots": shot_count,
        "image_name": image_path.name if image_path else None,
        "status": "running",
        "stage": "准备任务环境",
        "progress_pct": 2,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "started_ts": started_ts,
        "out_mp4": None,
        "mp4_url": None,
        "error": None,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job
        _save_jobs_unlocked()

    last_persist = [started_ts]

    def _on_progress(pct: int, stage: str) -> None:
        now = time.time()
        with _JOBS_LOCK:
            if job_id not in _JOBS or job.get("status") != "running":
                return
            job["progress_pct"] = max(int(job.get("progress_pct") or 0), int(pct))
            job["stage"] = stage
            if now - last_persist[0] >= 2.0 or pct in (100,):
                last_persist[0] = now
                _save_jobs_unlocked()

    def _worker() -> None:
        try:
            ev = run_pipeline(
                topic,
                out_mp4,
                image_path=image_path,
                provider=provider,
                cloud_consent=image_consent,
                image_mode=image_mode,
                tts_engine=tts_engine,
                fps=fps,
                shot_count=shot_count,
                run_l2=True,
                run_l3=run_l3,
                progress_cb=_on_progress,
            )
            rel = _safe_rel_path(out_mp4)
            done_ts = time.time()
            with _JOBS_LOCK:
                job["status"] = "ok"
                job["stage"] = "已完成"
                job["progress_pct"] = 100
                job["out_mp4"] = str(out_mp4)
                job["mp4_url"] = f"/media/{rel}" if rel else None
                job["actual_model"] = ev.get("actual_model")
                job["voice"] = ev.get("voice")
                job["duration"] = ev.get("total_duration")
                job["effective_image_mode"] = ev.get("image_mode")
                job["stage_seconds"] = ev.get("stage_seconds")
                job["finished_ts"] = done_ts
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                job["elapsed_s"] = round(max(0.0, done_ts - started_ts), 1)
                binding = ev.get("auto_stride")
                if binding:
                    job["stride_status"] = (
                        "未绑定，沿用原流程 · " + binding["warnings"][0]
                        if binding.get("warnings") else
                        "自动骨骼 · 原图挥手" if binding.get("source") == "standing_wave" else
                        "自动骨骼 · " + ("人物侧身重绘" if binding["kind"]=="human" else "四足原图绑定")
                    )
                _save_jobs_unlocked()
        except Exception as exc:
            done_ts = time.time()
            with _JOBS_LOCK:
                job["status"] = "failed"
                job["error"] = _safe_error(exc)
                job["finished_ts"] = done_ts
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                job["elapsed_s"] = round(max(0.0, done_ts - started_ts), 1)
                _save_jobs_unlocked()

    threading.Thread(target=_worker, daemon=True).start()
    return job


def _resume_generate_job(body: dict[str, Any]) -> dict[str, Any]:
    job_id = str(body.get("id") or "").strip()
    if not re.fullmatch(r"job-[0-9]{6}-[0-9a-f]{6}", job_id):
        raise ValueError("仅支持常规生成任务断点续跑")
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job or job.get("kind") != "generate":
            raise ValueError(f"未找到可续跑的任务: {job_id}")
        if job.get("status") == "running":
            raise ValueError("任务正在运行中")
        topic = str(job.get("topic") or "").strip()
        image_path = _job_image(job)
        options = Choices.parse(job, image_path is not None)
        provider, image_mode, tts_engine = options.provider, options.image_mode, options.tts
    # Check outside the queue lock. A voice installation check can start a subprocess.
    scopes, image_consent = options.authorize(body)
    with _JOBS_LOCK:
        if _JOBS.get(job_id) is not job or job.get("status") == "running":
            raise ValueError("任务已移除或正在运行中")
        job["services"] = scopes
        started_ts = time.time()
        job["status"] = "running"
        job["error"] = None
        job["stage"] = "断点续跑 · 恢复已完成阶段"
        job["progress_pct"] = 5
        job["started_ts"] = started_ts
        job["finished_ts"] = None
        job["finished_at"] = None
        job["elapsed_s"] = 0.0
        _save_jobs_unlocked()

    job_dir = RUNS_ROOT / "studio_jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = job_dir / "film.mp4"
    last_persist = [started_ts]

    def _on_progress(pct: int, stage: str) -> None:
        now = time.time()
        with _JOBS_LOCK:
            if job_id not in _JOBS or job.get("status") != "running":
                return
            job["progress_pct"] = max(int(job.get("progress_pct") or 0), int(pct))
            job["stage"] = stage
            if now - last_persist[0] >= 2.0 or pct in (100,):
                last_persist[0] = now
                _save_jobs_unlocked()

    def _worker() -> None:
        try:
            ev = run_pipeline(
                topic,
                out_mp4,
                image_path=image_path,
                provider=provider,
                cloud_consent=image_consent,
                run_l3=options.audit,
                image_mode=image_mode,
                tts_engine=tts_engine,
                fps=job.get("fps", 24),
                shot_count=job.get("shots"),
                run_l2=True,
                resume=True,
                progress_cb=_on_progress,
            )
            rel = _safe_rel_path(out_mp4)
            done_ts = time.time()
            with _JOBS_LOCK:
                job["status"] = "ok"
                job["stage"] = "已完成"
                job["progress_pct"] = 100
                job["out_mp4"] = str(out_mp4)
                job["mp4_url"] = f"/media/{rel}" if rel else None
                job["actual_model"] = ev.get("actual_model")
                job["voice"] = ev.get("voice")
                job["duration"] = ev.get("total_duration")
                job["effective_image_mode"] = ev.get("image_mode")
                job["stage_seconds"] = ev.get("stage_seconds")
                job["finished_ts"] = done_ts
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                job["elapsed_s"] = round(max(0.0, done_ts - started_ts), 1)
                _save_jobs_unlocked()
        except Exception as exc:
            done_ts = time.time()
            with _JOBS_LOCK:
                job["status"] = "failed"
                job["error"] = _safe_error(exc)
                job["finished_ts"] = done_ts
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                job["elapsed_s"] = round(max(0.0, done_ts - started_ts), 1)
                _save_jobs_unlocked()

    threading.Thread(target=_worker, daemon=True).start()
    return dict(job)


def _start_edit_job(body: dict[str, Any]) -> dict[str, Any]:
    run_dir_str = str(body.get("run_dir") or "").strip()
    shot_id = str(body.get("shot_id") or "").strip()
    note = str(body.get("note") or "").strip()
    if not run_dir_str or not shot_id or not note:
        raise ValueError("run_dir, shot_id, and note are required")

    src_dir = (RUNS_ROOT / run_dir_str).resolve()
    if _safe_rel_path(src_dir) != run_dir_str or src_dir == RUNS_ROOT.resolve():
        raise ValueError("Invalid run_dir outside runs/open_motion")

    if (src_dir / "local-plan.json").is_file():
        raise ValueError("此类结构化成片不支持单镜精修，请调整主题后新建任务")

    Choices.for_edit(body).authorize(body)
    job_id = f"edit-{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"
    dst_dir = RUNS_ROOT / "studio_jobs" / job_id
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = dst_dir / "film.mp4"
    run_l3 = bool(body.get("l3_audit"))

    started_ts = time.time()
    job = {
        "id": job_id,
        "kind": "edit",
        "topic": f"精修 {src_dir.name} / {shot_id}: {note[:40]}",
        "status": "running",
        "stage": "阶段 1/3 · 读取原工程与时间轴",
        "progress_pct": 5,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "started_ts": started_ts,
        "out_mp4": None,
        "mp4_url": None,
        "error": None,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job
        _save_jobs_unlocked()

    last_persist = [started_ts]

    def _on_edit_progress(pct: int, stage: str) -> None:
        now = time.time()
        with _JOBS_LOCK:
            if job_id not in _JOBS or job.get("status") != "running":
                return
            job["progress_pct"] = max(int(job.get("progress_pct") or 0), int(pct))
            job["stage"] = stage
            if now - last_persist[0] >= 2.0 or pct in (100,):
                last_persist[0] = now
                _save_jobs_unlocked()

    def _worker() -> None:
        try:
            ev = edit_existing_run(
                src_dir,
                {shot_id: note},
                out_mp4,
                run_l2=True,
                run_l3=run_l3,
                progress_cb=_on_edit_progress,
            )
            rel = _safe_rel_path(out_mp4)
            done_ts = time.time()
            with _JOBS_LOCK:
                job["status"] = "ok"
                job["stage"] = "已完成"
                job["progress_pct"] = 100
                job["out_mp4"] = str(out_mp4)
                job["mp4_url"] = f"/media/{rel}" if rel else None
                job["duration"] = ev.get("total_duration")
                job["stage_seconds"] = ev.get("stage_seconds")
                job["finished_ts"] = done_ts
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                job["elapsed_s"] = round(max(0.0, done_ts - started_ts), 1)
                _save_jobs_unlocked()
        except Exception as exc:
            done_ts = time.time()
            with _JOBS_LOCK:
                job["status"] = "failed"
                job["error"] = _safe_error(exc)
                job["finished_ts"] = done_ts
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                job["elapsed_s"] = round(max(0.0, done_ts - started_ts), 1)
                _save_jobs_unlocked()

    threading.Thread(target=_worker, daemon=True).start()
    return job


_JOB_FIELDS = frozenset("""
    id kind topic image_mode effective_image_mode tts voice provider status stage progress_pct
    mp4_url error created_at elapsed_s duration stage_seconds actual_model stride_status settings
    started_ts finished_at finished_ts vector_preview l3_audit shots fps review_version direction
""".split())


def _safe_error(exc):
    import os
    from motion.settings import MODEL_KEYS
    text = str(exc)
    for name in MODEL_KEYS:
        secret = os.getenv(name)
        if name.endswith("_KEY") and secret:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [redacted]", text)
    for path in (RUNS_ROOT.resolve(), PKG_DIR.parent, Path.home()):
        text = text.replace(str(path), "[local]")
    return text.splitlines()[0][:320] if text else "操作失败"


def _public_job(job):
    public = {key: value for key, value in job.items() if key in _JOB_FIELDS}
    if public.get("error"):
        public["error"] = _safe_error(public["error"])
    return public


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError):
            # Closing a tab can reset a persistent connection between requests.
            self.close_connection = True

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file_with_range(self, file_path: Path) -> None:
        if not file_path.is_file():
            self.send_error(404, "File not found")
            return
        size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        ctype = ctype or "application/octet-stream"

        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
            if m:
                start = int(m.group(1)) if m.group(1) else 0
                end = int(m.group(2)) if m.group(2) else size - 1
                end = min(end, size - 1)
                if start <= end < size:
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    try:
                        with file_path.open("rb") as fh:
                            fh.seek(start)
                            remaining = length
                            while remaining > 0:
                                chunk = fh.read(min(65536, remaining))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                remaining -= len(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        try:
            with file_path.open("rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _local_request(self):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]+)?", host) or (
                origin and origin != "http://" + host):
            self.close_connection = True
            self._send_json({"error":"请在本机使用工作台"}, status=403)
            return False
        return True

    def do_GET(self) -> None:
        if not self._local_request():
            return
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        asset = re.fullmatch(r"/api/agent/(svg-[a-f0-9]{12})/([1-9][0-9]{0,5})/([a-z0-9.-]+)", path)
        if asset:
            file = _agent_asset(asset[1], int(asset[2]), asset[3])
            if not file:
                self.send_error(404)
            elif file.name == "binding.html":
                raw = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Security-Policy", "sandbox allow-scripts allow-downloads; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._serve_file_with_range(file)
            return
        if path == "/healthz":
            from .llm import KEY_ENV
            ready = configured(KEY_ENV)
            self._send_json({"ok": True, "astra_provider": PROVIDER,
                             "credentials_configured": ready, "vision_configured": ready})
            return
        if path in ("/", "/index.html", "/create", "/library", "/rig"):
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self.send_error(404, "index.html missing")
                return
            raw = index_file.read_bytes()
            if Path("/usr/bin/say").is_file():
                raw = raw.replace(b'data-system-ready="0"', b'data-system-ready="1"')
            missing = " ".join(name for name in CLOUD_FIELDS if not configured(name))
            raw = raw.replace(b'data-missing-config=""', f'data-missing-config="{missing}"'.encode("ascii"))
            raw = raw.replace(b"OpenRouter", PROVIDER.encode("ascii"))
            raw = raw.replace(b"DeepSeek-V4.1-Flash", VISION_PROVIDER.encode("ascii") + b" / DeepSeek-V4.1-Flash")
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/runs":
            with _MEDIA_LOCK:
                runs = _scan_runs()
            self._send_json({"runs": runs})
            return

        if path == "/api/jobs":
            try:
                jobs, pagination = _select_jobs(parsed.query)
            except ValueError as exc:
                self._send_json({"error": _safe_error(exc)}, status=400)
                return
            visible = []
            for job in jobs:
                item = _enrich_job_timing(_visible_video(job))
                if _vector_preview(item, self.client_address[0] == "127.0.0.1"):
                    item["vector_preview"] = "/api/vector-preview/" + item["id"]
                visible.append(_public_job(item))
            self._send_json({"jobs": visible, **pagination})
            return

        match = re.fullmatch(r"/api/vector-preview/([a-z0-9-]+)", path)
        if match:
            with _JOBS_LOCK:
                job = _visible_video(_JOBS.get(match[1], {}))
            preview = _vector_preview(job, self.client_address[0] == "127.0.0.1")
            if not preview:
                self.send_error(404)
                return
            raw = preview.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png" if preview.suffix == ".png" else "image/svg+xml")
            self.send_header("Content-Security-Policy", "sandbox; default-src 'none'; style-src 'unsafe-inline'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path.startswith("/media/"):
            rel = path[len("/media/") :]
            target = RUNS_ROOT.resolve() / rel
            if (target.name not in ("film.mp4", "film.webm") or target.resolve() != target
                    or _safe_rel_path(target) != rel or not (target.parent / "evidence.json").is_file()):
                self.send_error(403, "Forbidden")
                return
            self._serve_file_with_range(target)
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if not self._local_request():
            return
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        length = int(self.headers.get("Content-Length") or "0")
        if path == "/api/auto-rig":
            if ((self.client_address[0] not in ("127.0.0.1", "::1"))
                    or self.headers.get("Origin") != "http://" + self.headers.get("Host", "")
                    or self.headers.get_content_type() != "application/octet-stream"):
                self._send_json({"error": "请在工作台主机访问 http://127.0.0.1:8765/rig"}, status=403)
                return
            if not 0 < length <= 12 * 1024**2:
                self._send_json({"error": "图片大小须在 12 MB 以内"}, status=413)
                return
            raw = self.rfile.read(length)
            from .rig_service import RigUnavailable, analyze_upload
            try:
                with _RIG_LOCK:
                    provider = self.headers.get("X-Pose-Provider", "local")
                    if provider == "local":
                        result = analyze_upload(raw)
                    else:
                        from .rig_service import analyze_api
                        result = analyze_api(raw, provider, self.headers.get("X-Image-Consent") == "yes")
            except RigUnavailable as exc:
                self._send_json({"error": _safe_error(exc)}, status=503)
            except (ValueError, OSError) as exc:
                self._send_json({"error": _safe_error(exc)}, status=422)
            except Exception:
                self._send_json({"error": "本机姿态推理或预览编码失败，请检查模型和 FFmpeg"}, status=500)
            else:
                self._send_json(result)
            return
        agent_key = re.fullmatch(r"/api/agent/(svg-[a-f0-9]{12})", path)
        if agent_key or path.startswith("/api/paper-portrait/"):
            if (self.headers.get("Origin") != "http://" + self.headers.get("Host", "")
                    or self.headers.get_content_type() != "application/json"):
                self.close_connection = True
                self._send_json({"error": "请在本工作台操作"}, status=403)
                return
            limit = 128 * 1024 if agent_key else (17 * 1024**2 if path == "/api/paper-portrait/start" else 4096)
            if not 0 < length <= limit:
                self.close_connection = True
                self._send_json({"error": "缺少内容或请求体过大"}, status=413)
                return
        if path in _IMAGE_ROUTES and not 0 < length <= 17 * 1024**2:
            self._send_json({"error": "上传文件过大"}, status=413)
            return
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return

        try:
            if agent_key:
                if not isinstance(body, dict):
                    raise ValueError("请提交动作检查参数")
                job = _agent_continue(agent_key[1], body)
                self._send_json({"ok": True, "job": _public_job(job)}, status=202)
                return
            if path in ("/api/video/delete", "/api/video/restore", "/api/jobs/delete"):
                if (self.headers.get("Origin") != "http://" + self.headers.get("Host", "")
                        or self.headers.get_content_type() != "application/json"):
                    self._send_json({"error": "请在本工作台操作"}, status=403)
                    return
                if path == "/api/jobs/delete":
                    _delete_queue_entry(body.get("id"))
                else:
                    _move_video(body.get("url"), restore=path.endswith("/restore"))
                self._send_json({"ok": True})
                return
            if path.startswith("/api/paper-portrait/"):
                from . import paper_portrait
                action = path[len("/api/paper-portrait/"):]
                if action == "film":
                    job = paper_portrait.submit(body, _start_svg_job)
                    self._send_json({"ok": True, "job": _public_job(job)}, status=202)
                else:
                    proof = paper_portrait.draft_action(action, body)
                    self._send_json(proof, status=202 if action == "start" else 200)
                return
            if path in _IMAGE_ROUTES:
                if (self.headers.get("Origin") != "http://" + self.headers.get("Host", "")
                        or self.headers.get_content_type() != "application/json"):
                    self._send_json({"error": "请在本工作台操作"}, status=403)
                    return
                if path == "/api/creative/preflight":
                    from . import creative
                    self._send_json(creative.preflight(body))
                    return
                if path == "/api/svg-motion/preflight":
                    from . import svg_task
                    self._send_json(svg_task.preflight(body))
                    return
                job = _start_svg_job(body, creative_mode=path == "/api/creative")
                self._send_json({"ok": True, "job": _public_job(job)}, status=202)
                return
            if path == "/api/generate/preflight":
                self._send_json(_preflight(body))
                return
            if path == "/api/generate":
                job = _start_generate_job(body)
                self._send_json({"ok": True, "job": _public_job(job)}, status=202)
                return
            if path == "/api/jobs/resume":
                job = _resume_generate_job(body)
                self._send_json({"ok": True, "job": _public_job(job)}, status=202)
                return
            if path == "/api/edit":
                job = _start_edit_job(body)
                self._send_json({"ok": True, "job": _public_job(job)}, status=202)
                return
        except ValueError as exc:
            self._send_json({"error": _safe_error(exc)}, status=400)
            return
        except Exception as exc:
            self._send_json({"error": _safe_error(exc)}, status=500)
            return

        self.send_error(404, "Not found")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open Motion Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    try:
        return serve(args.host, args.port)
    except ValueError as exc:
        parser.error(str(exc))


def serve(host: str, port: int) -> int:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Studio 仅在本机提供服务")
    load_env()
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    _load_persisted_jobs()
    server = ThreadingHTTPServer((host, port), StudioHandler)
    print(f"Open Motion Studio running at http://{host}:{server.server_port}/create", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
