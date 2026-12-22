"""End-to-end 5-stage Open Motion pipeline with Cross-Shot Shared Base Rig & L1/L2 Self-Healing."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
import re
import os
from typing import Any, Callable

from . import RUNNER_DIR
from .assets import prepare_local_asset, subject_hint
from .diagram import diagram_candidate, diagram_layout
from .layered_rig import animal_interaction, build_layered_rig, configure_animal
from .scene_vision import extract_visual_brief, scene_route_mode
from .codegen import edit_shot_code, generate_shared_base_code, generate_shot_code, repair_shot_code
from .illustrate import illustrate_subject_with_seedream
from .llm import MODEL_ID, sha256_bytes
from .planner import plan_storyboard
from .speaker_rig import compute_speech_drive
from .standing_wave import bind_wave, wave_request
from .tts import concat_wavs, resolve_minimax_voice, resolve_word_anchors, synthesize_shot_audio
from .unlimited_svg import trace_image_to_svg
from .vision_audit import audit_shot_strip, compose_contact_sheet

WIDTH = 1280
HEIGHT = 720
SAFE_AREA = {"top": 74, "bottom": 584, "left": 45, "right": 1235}


_ARTICULATED_ACTION_KEYWORDS = (
    "奔跑", "飞奔", "跑", "跳过", "跃过", "越过", "跨栏", "起跳", "跳跃",
    "走过", "行走", "迈步", "低头", "抬头", "弯腰", "捡起", "拾起", "卷起",
    "递给", "挥手", "翻滚", "扑", "游泳", "飞翔", "展翅",
)
_ILLUSTRATE_STYLE_RE = re.compile(
    r"Q版|卡通|插画|漫改|二次元|手绘风|绘本风|动漫风|萌系",
    re.I,
)


def resolve_image_mode(topic: str, requested_mode: str = "auto") -> str:
    """Route image tasks between transparent cutout, articulated vector rig, unlimited_svg, or illustrate."""
    if requested_mode in (
        "cutout", "stylized_rig", "unlimited_svg", "illustrate", "illustrate_svg",
        "diagram", "photo_multi_object", "storybook_layered", "layered_rig",
    ):
        return requested_mode
    if wave_request(topic) and subject_hint(topic) in ("human", "unknown"):
        return "cutout"
    if any(kw in topic for kw in _ARTICULATED_ACTION_KEYWORDS):
        return "stylized_rig"
    return "cutout"


def _run_node_json(
    script_name: str,
    payload: dict[str, Any],
    *,
    timeout: int = 120,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    from motion.settings import render_env
    script = RUNNER_DIR / script_name
    # Drain stderr while communicate() enforces one deadline for input, rendering and output.
    popen = subprocess.Popen(
        ["node", str(script)], env=render_env(), start_new_session=(os.name == "posix"),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    stream, popen.stderr = popen.stderr, None

    def _read_stderr():
        with stream:
            for line in stream:
                if line.startswith("__OM_PROGRESS__:"):
                    if on_progress:
                        try:
                            evt = json.loads(line.split(":", 1)[1])
                            if isinstance(evt, dict):
                                on_progress(evt)
                        except (ValueError, TypeError):
                            pass

    reader = threading.Thread(target=_read_stderr, daemon=True)
    reader.start()
    try:
        stdout, _ = popen.communicate(json.dumps(payload, ensure_ascii=False), timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            import signal
            try:
                os.killpg(popen.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            popen.kill()
        popen.wait()
        raise RuntimeError(f"Node runner {script_name} timed out") from None
    finally:
        reader.join(timeout=2)
    returncode = popen.returncode
    if returncode != 0:
        raise RuntimeError(f"Node runner {script_name} failed (exit {returncode})")
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Node runner {script_name} returned invalid JSON: {exc}") from None


def check_shot_l1(
    code: str,
    ctx_template: dict[str, Any],
    *,
    shared_base_code: str | None = None,
) -> dict[str, Any]:
    return _run_node_json(
        "sandbox_check.mjs",
        {"code": code, "ctx": ctx_template, "sharedBaseCode": shared_base_code},
        timeout=30,
    )


def check_shot_l2(
    code: str,
    ctx_template: dict[str, Any],
    *,
    shared_base_code: str | None = None,
) -> dict[str, Any]:
    return _run_node_json(
        "layout_audit.mjs",
        {"code": code, "ctx": ctx_template, "sharedBaseCode": shared_base_code},
        timeout=90,
    )


def check_shot_l3(
    *,
    shot_id: str,
    code: str,
    ctx_template: dict[str, Any],
    cues: list[dict[str, Any]],
    narration: str,
    visual_brief: str,
    out_dir: Path,
    shared_base_code: str | None = None,
    attempt: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_dir = out_dir / f"{shot_id}_l3_r{attempt}"
    cap = _run_node_json(
        "capture_strip.mjs",
        {
            "code": code,
            "ctx": ctx_template,
            "cues": cues,
            "sharedBaseCode": shared_base_code,
            "outDir": str(raw_dir),
        },
        timeout=90,
    )
    frame_paths = [Path(f["path"]) for f in cap["frames"]]
    strip_png = out_dir / f"{shot_id}.l3_r{attempt}.png"
    compose_contact_sheet(frame_paths, strip_png)
    return audit_shot_strip(
        shot_id=shot_id,
        narration=narration,
        visual_brief=visual_brief,
        frame_meta=cap["frames"],
        strip_png=strip_png,
    )


def _validate_shared_base(shared_base_code: str, theme: dict[str, Any]) -> dict[str, Any]:
    probe_shot = (
        "function renderShot(t, ctx) {"
        " const b = ctx.sharedBase ? ctx.sharedBase() : { defs: '', backdrop: '', foreground: '' };"
        " const h = ctx.renderHero ? ctx.renderHero(640, 360, {}) : '';"
        " return `<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1280 720\" width=\"1280\" height=\"720\">"
        "<defs>${b.defs || ''}</defs>${b.backdrop || ''}${h || ''}${b.foreground || ''}<rect x=\"0\" y=\"0\" width=\"1\" height=\"1\" opacity=\"0\"/></svg>`;"
        "}"
    )
    ctx = {
        "duration": 2.0,
        "width": WIDTH,
        "height": HEIGHT,
        "safeArea": SAFE_AREA,
        "theme": theme,
        "anchors": {},
        "assets": {},
    }
    return check_shot_l1(probe_shot, ctx, shared_base_code=shared_base_code)


# Keep planning and synthesis concurrent while bounding expensive Chromium jobs.
_RENDER_SLOTS = threading.BoundedSemaphore(max(1, int(os.getenv("OM_RENDER_JOBS", "1"))))


def _render_queued(payload, callback, report, pct):
    queued = time.monotonic()
    report(pct, "等待渲染空位")
    with _RENDER_SLOTS:
        started = time.monotonic()
        report(pct, "启动浏览器逐帧渲染")
        result = _run_node_json("render_film.mjs", payload, timeout=600, on_progress=callback)
        result["queueSec"] = round(started - queued, 3)
        result["processSec"] = round(time.monotonic() - started, 3)
        return result


def _fix_gaussian(code):
    # Only the unambiguous Gaussian idiom Math.exp(-x**2).
    pattern = r"Math\.exp\(\s*-\s*([a-zA-Z_$][\w$]*|\([\w$ .+*/-]+\))\s*\*\*\s*2\s*\)"
    return re.sub(pattern, lambda m: f"Math.exp(-({m[1]} ** 2))", code)


def _heal_existing_code(
    *,
    shot_id: str,
    initial_code: str,
    initial_meta: dict[str, Any],
    ctx_template: dict[str, Any],
    cues: list[dict[str, Any]],
    narration: str,
    visual_brief: str,
    shared_base_code: str | None,
    shots_dir: Path,
    max_repairs: int = 2,
    run_l2: bool = True,
    run_l3: bool = False,
    on_shot_state: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    code = initial_code
    llm_calls = [initial_meta]
    qa_history: list[dict[str, Any]] = []
    l3_used = False

    for attempt in range(max_repairs + 1):
        if on_shot_state is not None:
            on_shot_state("质检校验中" if attempt == 0 else f"质检复核中(第{attempt}次自修)")
        code_path = shots_dir / f"{shot_id}.js"
        code_path.write_text(code, encoding="utf-8")

        l1 = check_shot_l1(code, ctx_template, shared_base_code=shared_base_code)
        issues: list[str] = list(l1.get("errors") or [])
        local_fix = None
        if any("Unary operator used immediately before exponentiation" in e for e in issues):
            candidate = _fix_gaussian(code)
            if candidate != code:
                checked = check_shot_l1(candidate, ctx_template, shared_base_code=shared_base_code)
                if checked.get("ok") and not checked.get("errors"):
                    local_fix = "gaussian_exponent"
                    code = candidate
                    code_path.write_text(code, encoding="utf-8")
                    l1, issues = checked, []

        l2: dict[str, Any] = {"ok": True, "errors": [], "warnings": [], "samples": []}
        if not issues and run_l2:
            l2 = check_shot_l2(code, ctx_template, shared_base_code=shared_base_code)
            issues.extend(l2.get("errors") or [])

        l3: dict[str, Any] = {"ok": True, "verdict": "skipped", "issues": []}
        if not issues and run_l3 and not l3_used:
            l3_used = True
            l3, l3_meta = check_shot_l3(
                shot_id=shot_id,
                code=code,
                ctx_template=ctx_template,
                cues=cues,
                narration=narration,
                visual_brief=visual_brief,
                out_dir=shots_dir,
                shared_base_code=shared_base_code,
                attempt=attempt,
            )
            llm_calls.append(l3_meta)
            if not l3.get("ok"):
                issues.extend([f"[L3 Visual Audit] {msg}" for msg in (l3.get("issues") or [])])

        qa_history.append(
            {
                "attempt": attempt,
                "local_fix": local_fix,
                "l1_ok": bool(l1.get("ok")),
                "l2_ok": bool(l2.get("ok")),
                "l3_verdict": l3.get("verdict"),
                "errors": issues,
                "warnings": l2.get("warnings") or [],
                **({"tracks": l2["tracks"]} if l2.get("tracks") else {}),
                **({"transfer": l2["transfer"]} if l2.get("transfer") else {}),
            }
        )

        if not issues:
            if on_shot_state is not None:
                on_shot_state("已完成")
            return {
                "shot_id": shot_id,
                "code_path": str(code_path),
                "code_sha256": sha256_bytes(code.encode("utf-8")),
                "qa_passed": True,
                "repairs_used": attempt,
                "qa_history": qa_history,
                "llm_calls": llm_calls,
            }

        if attempt < max_repairs:
            if on_shot_state is not None:
                on_shot_state(f"自修第{attempt + 1}次")
            (shots_dir / f"{shot_id}.attempt_{attempt}.js").write_text(code, encoding="utf-8")
            code, rep_meta = repair_shot_code(
                shot_id=shot_id,
                previous_code=code,
                issues=issues,
                safe_area=SAFE_AREA,
                attempt=attempt + 1,
            )
            llm_calls.append(rep_meta)

    last_errors = qa_history[-1]["errors"]
    raise RuntimeError(f"Shot {shot_id} failed QA after {max_repairs} repairs: {last_errors}")


def _generate_and_heal_shot(
    *,
    plan: dict[str, Any],
    shot: dict[str, Any],
    shot_index: int,
    total_shots: int,
    duration: float,
    anchors: dict[str, dict[str, float]],
    cues: list[dict[str, Any]],
    words: list[dict[str, Any]] | None = None,
    speech_drive: list[dict[str, float]],
    fps: int,
    start_s: float = 0.0,
    assets_full: dict[str, Any],
    assets_summary: dict[str, Any],
    shared_base_code: str | None,
    shots_dir: Path,
    max_repairs: int = 2,
    run_l2: bool = True,
    run_l3: bool = False,
    resume: bool = False,
    on_shot_state: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    shot_id = shot["id"]
    ctx_template = {
        "duration": duration,
        "fps": fps,
        "width": WIDTH,
        "height": HEIGHT,
        "safeArea": SAFE_AREA,
        "theme": plan["theme"],
        "anchors": anchors,
        "words": words or [],
        "eyeView": shot.get("eye_view"),
        "speechDrive": speech_drive,
        "assets": assets_full if shot.get("use_input_image") else {},
        "trackSpec": _track_spec(plan, shot),
        "shotStart": start_s,
        "lastShot": shot_index == total_shots - 1,
    }

    existing_js = shots_dir / f"{shot_id}.js"
    if resume and existing_js.is_file() and existing_js.stat().st_size > 50:
        if on_shot_state is not None:
            on_shot_state("复用已过检代码")
        code = existing_js.read_text(encoding="utf-8")
        gen_meta: dict[str, Any] = {"stage": f"resume:{shot_id}", "provider": "cache", "reused": True}
    else:
        if on_shot_state is not None:
            on_shot_state("生成代码中")
        code, gen_meta = generate_shot_code(
            plan=plan,
            shot=shot,
            shot_index=shot_index,
            total_shots=total_shots,
            duration=duration,
            anchors=anchors,
            safe_area=SAFE_AREA,
            assets_summary=assets_summary if shot.get("use_input_image") else {},
            shared_base_code=shared_base_code,
        )

    return _heal_existing_code(
        shot_id=shot_id,
        initial_code=code,
        initial_meta=gen_meta,
        ctx_template=ctx_template,
        cues=cues,
        narration=shot["narration"],
        visual_brief=shot["visual_brief"],
        shared_base_code=shared_base_code,
        shots_dir=shots_dir,
        max_repairs=max_repairs,
        run_l2=run_l2,
        run_l3=run_l3,
        on_shot_state=on_shot_state,
    )


def _track_spec(plan, shot):
    if plan.get("diagram"):
        spec = {"roles": shot["tracks"], "contacts": shot.get("contacts", [])}
        if plan["diagram"].get("interactions"):
            spec["interactions"] = plan["diagram"]["interactions"]
        return spec
    return None


def _layered_image_meta(path: Path, kind: str) -> dict[str, Any]:
    """The planner only needs the source image and route, never the generated paths."""
    from PIL import Image, ImageOps
    from .assets import _extract_palette
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
        w, h = im.size
        palette = _extract_palette(im)
    return dict(width=w, height=h, aspect=round(w / max(h, 1), 4),
                matted_transparent=True, palette=palette, subject_kind=kind)


def _plan_layered(path: Path, kind: str, topic: str, shots: int | None):
    meta = _layered_image_meta(path, kind)
    stride = "layered_human" if kind == "human" else "layered_quadruped"
    start = time.monotonic()
    planned = plan_storyboard(
        topic, has_image=True, image_mode="cutout", image_meta={**meta, "auto_stride": stride}, shot_count=shots,
    )
    return meta, planned, start, time.monotonic()


def run_pipeline(
    topic: str,
    out_mp4: Path,
    *,
    image_path: Path | None = None,
    cloud_consent: bool = False,
    image_mode: str = "auto",
    provider: str = "openrouter",
    tts_engine: str = "minimax",
    voice: str | None = None,
    fps: int = 24,
    shot_count: int | None = None,
    max_repairs: int = 2,
    run_l2: bool = True,
    run_l3: bool = False,
    public_vision: bool = False,
    max_workers: int = 4,
    resume: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    def _report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(max(0, min(100, int(pct))), stage)
            except Exception:
                pass

    if provider != "openrouter":
        raise ValueError("常规生成仅支持 OpenRouter 云端 API")
    if tts_engine not in ("system", "edge", "minimax"):
        raise ValueError("未知配音引擎")
    if image_path is not None and image_mode != "diagram" and cloud_consent is not True:
        raise ValueError("带图生成需授权上传至所选模型服务")
    if image_path and image_mode in ("original", "auto_stride"):
        if run_l3 or public_vision:
            raise ValueError("此渲染路径不支持 L3 代码返修")
        from .local_film import generate
        return generate(topic, out_mp4, image_path=image_path, fps=fps, shot_count=shot_count,
                        voice=voice, report=_report, resume=resume,
                        image_mode=image_mode, tts_engine=tts_engine)
    if image_mode == "diagram" and not image_path:
        raise ValueError("示意图分层需要一张平面示意图")
    out_mp4 = Path(out_mp4).expanduser().resolve()
    work_dir = out_mp4.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = work_dir / "audio"
    shots_dir = work_dir / "shots"
    assets_dir = work_dir / "assets"
    audio_dir.mkdir(exist_ok=True)
    shots_dir.mkdir(exist_ok=True)
    timings = {}
    tick = time.monotonic()
    def mark_stage(name):
        nonlocal tick
        now = time.monotonic()
        timings[name] = round(now - tick, 3)
        tick = now

    _report(3, "准备任务环境")

    # Stage 1: Local asset prep (or Unlimited-SVG vectorization) + storyboard planning
    effective_image_mode = resolve_image_mode(topic, image_mode) if image_path is not None else "none"
    from .auto_stride import prepare, wants_pickup, wants_stride
    binding = rig = None
    layout = None
    visual_brief: dict[str, Any] | None = None
    plan_path = work_dir / "storyboard.json"
    cached_plan = json.loads(plan_path.read_text(encoding="utf-8")) if resume and plan_path.is_file() else None
    # A resume must not reclassify an existing cutout, or send an existing
    # diagram through remote matting if its source file has changed.
    cached_diag_mode = (cached_plan.get("diagram") or {}).get("source_mode") if cached_plan else None
    auto_diagram = image_mode == "auto" and (
        bool(cached_plan.get("diagram")) and cached_diag_mode != "photo_multi_object"
        if cached_plan is not None else diagram_candidate(topic)
    )
    if image_path and (image_mode == "diagram" or auto_diagram):
        _report(5, "阶段 1/4 · 本机检测示意图色块和布局")
        layout = diagram_layout(image_path)
        if layout:
            effective_image_mode = "diagram"
        elif image_mode == "diagram":
            raise ValueError("未识别出足够的平面色块，请使用清晰的平面示意图或另选带图策略")
    if (
        cached_plan is not None
        and cached_diag_mode != "photo_multi_object"
        and cached_plan.get("diagram") != ({"request": topic, "layout": layout} if layout else None)
    ):
        raise ValueError("缓存分镜与当前示意图策略或布局不一致，请新建任务")

    # Non-flat multi-object photo & stateful storybook routing (requires cloud_consent).
    scene_mode: str | None = None
    if image_path and not layout and cloud_consent:
        if image_mode in ("photo_multi_object", "storybook_layered"):
            scene_mode = image_mode
        elif image_mode == "auto":
            if cached_plan is not None:
                if cached_diag_mode == "photo_multi_object":
                    scene_mode = "photo_multi_object"
                elif cached_plan.get("visual_brief"):
                    scene_mode = "storybook_layered"
            else:
                scene_mode = scene_route_mode(topic, image_path)

    assets_full: dict[str, Any] = {}
    assets_summary: dict[str, Any] = {}
    image_meta: dict[str, Any] | None = None
    pre_llm_calls: list[dict[str, Any]] = []

    if image_path and scene_mode:
        cached_vb = assets_dir / "visual_brief.json"
        if resume and cached_vb.is_file():
            _report(7, "阶段 1/4 · 复用已有场景视觉摘要")
            visual_brief = json.loads(cached_vb.read_text(encoding="utf-8"))
        else:
            _report(7, "阶段 1/4 · 看图提取场景分层与道具摘要")
            visual_brief, vb_meta = extract_visual_brief(image_path, topic, scene_mode, out_dir=assets_dir)
            pre_llm_calls.append(vb_meta)
        effective_image_mode = scene_mode

    # Generalized layered SVG IK rig (human & quadruped) or local auto_stride fallback.
    layered_rig_used = False
    early_plan = None
    planning_parallel = None
    pickup = bool(image_path and subject_hint(topic) == "human" and wants_pickup(topic))
    contact = animal_interaction(topic) if image_path and subject_hint(topic) == "animal" and shot_count in (None, 1) else None
    if (
        image_path
        and not layout
        and not scene_mode
        and (image_mode == "layered_rig" or (image_mode == "auto" and (wants_stride(topic) or pickup)))
    ):
        subj_kind = subject_hint(topic)
        if cloud_consent and subj_kind in ("human", "animal"):
            cached_lr = assets_dir / "layered_rig" / "layered_rig.json"
            pending_plan = None
            try:
                if resume and cached_lr.is_file():
                    _report(6, "阶段 1/4 · 复用已有分层骨骼画稿")
                    rig = json.loads(cached_lr.read_text(encoding="utf-8"))
                else:
                    parallel = not resume and max_workers > 1
                    _report(6, "阶段 1/4 · 并行生成角色画稿和分镜" if parallel else "阶段 1/4 · 看图生成分层矢量骨骼角色")
                    with ThreadPoolExecutor(max_workers=1) as planner:
                        if parallel:
                            pending_plan = planner.submit(
                                copy_context().run, _plan_layered, image_path, subj_kind, topic,
                                1 if contact else shot_count,
                            )
                        art_start = time.monotonic()
                        rig, lr_meta = build_layered_rig(
                            image_path, assets_dir / "layered_rig", topic, kind=subj_kind, interaction=contact
                        )
                        art_end = time.monotonic()
                        if pending_plan and not pending_plan.done():
                            _report(10, "阶段 1/4 · 画稿已生成，等待分镜")
                    pre_llm_calls.append(lr_meta)
                rig["run"] = bool(re.search(r"跑(?!道)|run|jog", topic, re.I))
                binding = {"kind": rig["kind"], "source": "layered_rig", "warnings": []}
                effective_image_mode = "cutout"
                layered_rig_used = True
            except Exception as exc:
                if image_mode == "layered_rig" or pickup or contact:
                    raise
                binding = {"source": "layered_rig_fallback", "warnings": [f"分层骨骼生成回退本地绑定: {exc}"]}
                rig = None
            # Resolve the planner outside the drawing fallback. A planning error
            # must not change the actor, and a fallback needs its own metadata.
            if pending_plan is not None:
                if layered_rig_used:
                    image_meta, early_plan, plan_start, plan_end = pending_plan.result()
                    planning_parallel = {
                        "art_s": round(art_end - art_start, 3),
                        "storyboard_s": round(plan_end - plan_start, 3),
                        "overlap_s": round(max(0, min(art_end, plan_end) - max(art_start, plan_start)), 3),
                    }
                elif pending_plan.exception() is None:
                    _, (_, discarded_meta), _, _ = pending_plan.result()
                    pre_llm_calls.append({**discarded_meta, "discarded": "layered_rig_fallback"})
        if not rig and image_mode == "auto":
            _report(5, "阶段 1/4 · 检测主体骨骼与步态绑定")
            rig, binding = prepare(image_path, assets_dir / "stride", topic)
            if rig:
                effective_image_mode = "cutout"

    # Under auto + cloud_consent, honor explicit Q-version/cartoon/illustration style cues.
    if (
        image_path is not None
        and image_mode == "auto"
        and effective_image_mode == "cutout"
        and cloud_consent
        and not rig
        and not layout
        and not scene_mode
        and _ILLUSTRATE_STYLE_RE.search(topic)
    ):
        from .eye_focus import wants_eye
        from .scene_vision import _PRESERVE_PHOTO_RE
        if not wants_eye(topic) and not _PRESERVE_PHOTO_RE.search(topic):
            effective_image_mode = "illustrate"

    if image_path is not None:
        if layout:
            _report(8, "阶段 1/4 · 示意图分层重绘，跳过整图去背")
            image_meta = layout
        elif visual_brief is not None:
            _report(8, "阶段 1/4 · 按原图视觉摘要分层重绘，跳过整图去背")
            image_meta = visual_brief
        elif layered_rig_used and rig is not None:
            if image_meta is None:
                _report(8, "阶段 1/4 · 分层骨骼画稿已就绪，跳过整图去背")
                image_meta = _layered_image_meta(image_path, "human" if rig["kind"] == "layered_human" else "animal")
            # 1x1 transparent PNG placeholder; boundActor renders the layered SVG directly.
            _tiny_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
            assets_full["subject"] = {
                "name": "subject",
                "path": str(image_path),
                **image_meta,
                "face_rig": None,
                "data_uri": _tiny_uri,
            }
            assets_summary["subject"] = {**image_meta, "has_face_rig": False}
        elif effective_image_mode in ("unlimited_svg", "illustrate_svg"):
            svg_source = image_path
            use_matte = effective_image_mode == "illustrate_svg"
            svg_face_rig = None
            if use_matte:
                _report(7, "阶段 1/4 · 生成主题插画并去背")
                asset, ill_metas = illustrate_subject_with_seedream(
                    image_path, topic, assets_dir, name="subject", natural_pose=True
                )
                pre_llm_calls.extend(ill_metas)
                svg_source = Path(asset["path"])
                svg_face_rig = asset.get("face_rig")
                effective_image_mode = "unlimited_svg"
            _report(11, "阶段 1/4 · 千帆矢量化主体图层")
            svg_asset, usvg_meta = trace_image_to_svg(svg_source, assets_dir, name="subject", preserve_alpha=use_matte)
            usvg_meta["source_mode"] = image_mode
            pre_llm_calls.append(usvg_meta)
            if use_matte and svg_asset.get("prep_png"):
                try:
                    from .speaker_rig import detect_face_rig
                    aligned_rig = detect_face_rig(Path(svg_asset["prep_png"]))
                    if aligned_rig:
                        svg_face_rig = aligned_rig
                except Exception:
                    pass
            assets_full["subject_svg"] = {
                "viewBox": svg_asset["viewBox"],
                "vbX": svg_asset["vbX"],
                "vbY": svg_asset["vbY"],
                "vbW": svg_asset["vbW"],
                "vbH": svg_asset["vbH"],
                "inner": svg_asset["inner"],
                "fills": svg_asset["fills"],
                "path_count": svg_asset["path_count"],
                "face_rig": svg_face_rig,
            }
            image_meta = {
                "viewBox": svg_asset["viewBox"],
                "vbW": svg_asset["vbW"],
                "vbH": svg_asset["vbH"],
                "path_count": svg_asset["path_count"],
                "fills": svg_asset["fills"],
                "has_face_rig": bool(svg_face_rig),
            }
            assets_summary["subject_svg"] = {
                **image_meta,
                "usage": (
                    "Call ctx.renderSubjectSvg(cx, cy, targetSize, { groundFeet: true, skewXDeg, scaleX, scaleY, "
                    "lookX, lookY, mood, blink, openness, shadow, opacity }) to render the Unlimited-SVG subject. "
                    "When has_face_rig is true, passing lookX (-1..1), lookY (-1..1, negative=look up, positive=look down), "
                    "mood ('smile'|'curious'|'awe'|'pensive'), blink (0..1), and openness (0..1 from ctx.speechActivity(t).openness) "
                    "automatically drives accurate eyes, gaze, eyelids, mouth emotion, lip-sync, and a grounded floor shadow."
                ),
            }
            if svg_asset["byte_size"] <= 20000:
                assets_summary["subject_svg"]["raw_svg_reference"] = svg_asset["raw_svg"]
        elif effective_image_mode == "illustrate":
            if resume and (assets_dir / "subject.png").is_file():
                _report(8, "阶段 1/4 · 复用已有插画母版")
                asset = prepare_local_asset(
                    assets_dir / "subject.png", assets_dir, name="subject",
                    auto_matte=False, subject_kind=subject_hint(topic))
            else:
                _report(8, "阶段 1/4 · 生成主题插画母版")
                asset, ill_metas = illustrate_subject_with_seedream(image_path, topic, assets_dir, name="subject")
                pre_llm_calls.extend(ill_metas)
            image_meta = {
                "width": asset["width"],
                "height": asset["height"],
                "aspect": asset["aspect"],
                "matted_transparent": asset["matted_transparent"],
                "palette": asset["palette"],
                "style_label": asset.get("style_label", "2D 主题插画"),
            }
            assets_full["subject"] = asset
            assets_summary["subject"] = {
                **image_meta,
                "has_face_rig": bool(asset.get("face_rig")),
                "usage": "Call ctx.renderAnimatedSubject(t, x, y, width, height) ON TOP of all clouds/mist/backdrop layers to render the theme-matched illustration with live audio lip-sync, blinking & gentle breathing.",
            }
        else:
            cached_subject = assets_dir / "subject.png"
            reuse_subject = bool(resume and not rig and cached_subject.is_file())
            _report(8, "阶段 1/4 · 复用已有抠图素材" if reuse_subject else "阶段 1/4 · 预处理图片与主体抠图")
            asset = prepare_local_asset(
                assets_dir / "stride/bound.png" if rig else (cached_subject if reuse_subject else image_path),
                assets_dir,
                name="subject", auto_matte=(not rig and not reuse_subject), face_tracking=not rig,
                subject_kind=rig["kind"] if rig else subject_hint(topic))
            image_meta = {
                "width": asset["width"],
                "height": asset["height"],
                "aspect": asset["aspect"],
                "matted_transparent": asset["matted_transparent"],
                "palette": asset["palette"],
            }
            if effective_image_mode == "cutout":
                assets_full["subject"] = asset
                assets_summary["subject"] = {
                    **image_meta,
                    "has_face_rig": bool(asset.get("face_rig")),
                    "usage": "Call ctx.renderAnimatedSubject(t, x, y, width, height) (or <image href=\"${ctx.assets.subject.data_uri}\"/>) ON TOP of all backdrop layers.",
                }

    wave = None
    if "subject" in assets_full:
        subject = assets_full["subject"]
        kind = subject.get("subject_kind", subject_hint(topic))
        image_meta["subject_kind"] = kind
        summary = assets_summary["subject"]
        summary["subject_kind"] = kind
        if effective_image_mode == "cutout" and not rig:
            from .eye_focus import bind_eye, wants_eye
            if wants_eye(topic):
                summary["eye_focus"] = image_meta["eye_focus"] = bind_eye(subject, topic)
            elif (image_mode == "auto" and kind in ("human", "unknown") and shot_count in (None, 1)
                  and (cached_plan is None or cached_plan.get("standing_wave"))):
                request = wave_request(topic)
                if request and subject.get("path") and subject.get("matted_transparent"):
                    wave = bind_wave(Path(subject["path"]), request)
                    if wave:
                        subject.update(auto_stride=wave, face_rig=None)
                        image_meta["standing_wave"] = request
                        summary.update(auto_stride=wave["kind"], has_face_rig=False,
                                       usage="One stationary renderAnimatedSubject with distance=0, total=1.")
                        binding = dict(kind="human", source="standing_wave", **request)
        if kind in ("animal", "object"):
            subject["face_rig"] = None
            summary["has_face_rig"] = False
            summary["usage"] = (
                "Use the transparent subject with species-appropriate motion. "
                "No human gestures, speech or facial overlays."
                if kind == "animal" else
                "Animate the transparent object without human gestures or lip sync."
            )

    if rig:
        subject.update(auto_stride=rig, face_rig=None)
        image_meta["auto_stride"] = rig["kind"]
        sph = (
            rig["stride_per_height"]
            if "stride_per_height" in rig
            else rig["stride"] / (400 if rig["kind"] == "human" else 1)
        )
        stride_usage = (
            "Mandatory locomotion API for every subject shot. World distance drives steps. "
            "Pass optional neckPitch (+40..+60 to dip/sniff/duck under branch, -15..-25 to reach up) and headPitch inside locomotion."
            if rig["kind"] == "layered_quadruped"
            else "Mandatory locomotion API for every subject shot. World distance drives steps; pass walkUntil for walk-to-run acceleration."
        )
        summary.update(
            auto_stride=rig["kind"],
            has_face_rig=False,
            stride_per_height=sph,
            usage=stride_usage,
        )
        if rig.get("interaction"):
            summary["usage"] += " " + configure_animal(rig, rig["interaction"])
            binding["interaction"] = rig["interaction"]

    if cached_plan is not None:
        _report(15, "阶段 1/4 · 复用已有分镜脚本")
        plan = cached_plan
        plan_meta: dict[str, Any] = {"stage": "resume:storyboard", "provider": "cache", "reused": True}
    else:
        if early_plan is not None:
            _report(15, "阶段 1/4 · 角色画稿和分镜已就绪")
            plan, plan_meta = early_plan
        else:
            _report(15, "阶段 1/4 · AI 规划分镜脚本")
            plan, plan_meta = plan_storyboard(
                topic,
                has_image=image_path is not None,
                image_mode=effective_image_mode,
                image_meta=image_meta,
                shot_count=1 if wave or (rig and rig.get("interaction")) else shot_count,
            )
        if wave:
            if len(plan["shots"]) != 1:
                raise ValueError("原地挥手需要一个连续镜头")
            plan["standing_wave"] = True
            plan["shared_rig"]["needed"] = False
            plan["shots"][0]["use_input_image"] = True
        elif rig:
            plan["shared_rig"] = {**(plan.get("shared_rig") or {}), "needed": False}
            if not any(s.get("use_input_image") for s in plan["shots"]):
                for s in plan["shots"]:
                    s["use_input_image"] = True
        elif effective_image_mode == "stylized_rig":
            plan.setdefault("shared_rig", {})["needed"] = True
            for s in plan["shots"]:
                s["use_input_image"] = False
        elif effective_image_mode == "unlimited_svg":
            for s in plan["shots"]:
                s["use_input_image"] = True
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    # Stage 2: Audio-First synthesis & real word anchor alignment
    total_planned_shots = len(plan["shots"])
    if rig and rig.get("interaction") and total_planned_shots != 1:
        raise ValueError("动物接触动作需要一个连续镜头，请重新规划单镜分镜")
    if pickup and rig and rig["kind"] == "layered_human" and total_planned_shots == 1:
        rig["requiresGrip"] = True
        assets_summary["subject"]["requiresGrip"] = True
    mark_stage("planning")
    _report(24, f"阶段 2/4 · 合成配音与时间轴 (0/{total_planned_shots} 镜)")
    shot_audio_records: list[dict[str, Any]] = []
    wav_paths: list[Path] = []
    # A fresh shared stage depends only on the plan, never on synthesized audio.
    cached_sb = shots_dir / "shared_base.js"
    needs_base = (plan.get("shared_rig") or {}).get("needed") and total_planned_shots > 1
    reuse_base = needs_base and resume and cached_sb.is_file() and cached_sb.stat().st_size > 50
    with ThreadPoolExecutor(max_workers=1) as base_pool:
        pending_base = None
        if needs_base and not reuse_base:
            pending_base = base_pool.submit(generate_shared_base_code, plan=plan, safe_area=SAFE_AREA)
        for s_idx_tts, shot in enumerate(plan["shots"], 1):
            _report(
                24 + int(13 * (s_idx_tts - 1) / max(1, total_planned_shots)),
                f"阶段 2/4 · 合成配音与字幕对齐 ({s_idx_tts}/{total_planned_shots} 镜)",
            )
            wav_path = audio_dir / f"{shot['id']}.wav"
            effective_voice = resolve_minimax_voice(topic, voice) if tts_engine == "minimax" else voice
            audio_info = synthesize_shot_audio(
                shot["narration"],
                wav_path,
                engine=tts_engine,
                voice=effective_voice,
            )
            anchors = resolve_word_anchors(shot["anchor_words"], audio_info["words"], audio_info["duration"])
            audio_info["anchors"] = anchors
            audio_info["speech_drive"] = compute_speech_drive(
                wav_path, audio_info["words"], audio_info["duration"], fps=fps
            )
            audio_info["shot_id"] = shot["id"]
            if wave:
                wave["duration"] = audio_info["duration"]
            shot_audio_records.append(audio_info)
            wav_paths.append(wav_path)

        master_wav = audio_dir / "master.wav"
        total_duration = concat_wavs(wav_paths, master_wav)
        mark_stage("speech")
        _report(38, f"阶段 2/4 · 配音完成（共 {total_planned_shots} 镜 · {total_duration:.1f}s）")
        if pending_base is not None:
            _report(40, "阶段 3/4 · 等待并行生成的跨镜共享舞台")
            sb_code, sb_meta = pending_base.result()

    # Shared stage timing counts only the remaining wait and validation.
    all_llm_calls = [*pre_llm_calls, plan_meta]
    shared_base_code: str | None = None
    shared_base_path: Path | None = None
    if reuse_base:
        _report(40, "阶段 3/4 · 复用已有跨镜共享舞台")
        shared_base_code = cached_sb.read_text(encoding="utf-8")
        shared_base_path = cached_sb
    elif pending_base is not None:
        all_llm_calls.append(sb_meta)
        sb_check = _validate_shared_base(sb_code, plan["theme"])
        if sb_check.get("ok"):
            shared_base_code = sb_code
            shared_base_path = cached_sb
            shared_base_path.write_text(sb_code, encoding="utf-8")
        else:
            (shots_dir / "shared_base.rejected.js").write_text(sb_code, encoding="utf-8")

    # Stage 3: Parallel per-shot open codegen + L1/L2 self-healing
    total_shots = len(plan["shots"])
    shot_results_map: dict[str, dict[str, Any]] = {}
    shot_state_lock = threading.Lock()
    shot_states: dict[str, str] = {s["id"]: "排队中" for s in plan["shots"]}

    def _update_shot_progress(sid: str, state: str) -> None:
        if progress_cb is None:
            return
        with shot_state_lock:
            shot_states[sid] = state
            weights = []
            for st in shot_states.values():
                if st == "已完成":
                    weights.append(1.0)
                elif st.startswith("质检复核") or st.startswith("自修"):
                    weights.append(0.68)
                elif st.startswith("质检"):
                    weights.append(0.55)
                elif st == "生成代码中":
                    weights.append(0.25)
                else:
                    weights.append(0.0)
            frac = sum(weights) / max(1, total_shots)
            done_n = sum(1 for st in shot_states.values() if st == "已完成")
            active = [f"{k} {v}" for k, v in shot_states.items() if v != "已完成"]
            pct = 45 + int(30 * frac)
            if done_n >= total_shots:
                msg = f"阶段 3/4 · 全部镜头代码通过质检 ({total_shots}/{total_shots} 镜)"
            else:
                tail = "，".join(active[:2]) + ("…" if len(active) > 2 else "")
                msg = f"阶段 3/4 · 生成镜头代码 ({done_n}/{total_shots} 完成" + (f" · {tail})" if tail else ")")
        _report(pct, msg)

    mark_stage("shared")
    _report(45, f"阶段 3/4 · 并发生成镜头动画代码 (0/{total_shots} 完成)")
    with ThreadPoolExecutor(max_workers=min(max_workers, total_shots)) as pool:
        future_map = {}
        cursor_s = 0.0
        for idx, (shot, audio_info) in enumerate(zip(plan["shots"], shot_audio_records)):
            audio_info["start_s"] = round(cursor_s, 4)
            cursor_s += audio_info["duration"]
            allow_l3 = bool(run_l3 and (not (shot.get("use_input_image") or layout) or public_vision))
            sid_cur = shot["id"]
            fut = pool.submit(
                _generate_and_heal_shot,
                plan=plan,
                shot=shot,
                shot_index=idx,
                total_shots=total_shots,
                duration=audio_info["duration"],
                start_s=audio_info["start_s"],
                anchors=audio_info["anchors"],
                cues=audio_info["cues"],
                words=audio_info.get("words") or [],
                speech_drive=audio_info["speech_drive"],
                fps=fps,
                assets_full=assets_full,
                assets_summary=assets_summary,
                shared_base_code=shared_base_code,
                shots_dir=shots_dir,
                max_repairs=max_repairs,
                run_l2=run_l2,
                run_l3=allow_l3,
                resume=resume,
                on_shot_state=lambda st, _sid=sid_cur: _update_shot_progress(_sid, st),
            )
            future_map[fut] = shot["id"]

        for fut in as_completed(future_map):
            res = fut.result()
            shot_results_map[res["shot_id"]] = res

    mark_stage("shots")
    # Assemble timeline manifest for Stage 4 renderer
    timeline_shots: list[dict[str, Any]] = []
    qa_summary: list[dict[str, Any]] = []

    for shot, audio_info in zip(plan["shots"], shot_audio_records):
        sid = shot["id"]
        sres = shot_results_map[sid]
        all_llm_calls.extend(sres["llm_calls"])
        qa_summary.append(
            {
                "shot_id": sid,
                "qa_passed": sres["qa_passed"],
                "repairs_used": sres["repairs_used"],
                "history": sres["qa_history"],
            }
        )
        cues = audio_info["cues"]
        eye_view = shot.get("eye_view") if assets_full.get("subject", {}).get("eye_focus") else None
        if eye_view == "pixels":
            from .eye_focus import pixel_cues
            cues = pixel_cues(cues, audio_info.get("words") or [])
        timeline_shots.append(
            {
                "id": sid,
                "title": shot.get("title", ""),
                "narration": shot["narration"],
                "start_s": audio_info["start_s"],
                "duration": audio_info["duration"],
                "anchors": audio_info["anchors"],
                "cues": cues,
                "eye_view": eye_view,
                "words": audio_info.get("words") or [],
                "speech_drive": audio_info["speech_drive"],
                "code_path": sres["code_path"],
                "use_input_image": bool(shot.get("use_input_image")),
            }
        )

    # Stage 3.5: Pre-render DWPose-133 + MaskAwareSkinner articulated character frames
    # whenever a rigged human illustration/portrait is used in the film.
    articulated_summary: dict[str, Any] | None = None
    subj_asset = assets_full.get("subject") if isinstance(assets_full, dict) else None
    if (
        isinstance(subj_asset, dict)
        and subj_asset.get("subject_kind") not in ("animal", "object")
        and subj_asset.get("face_rig")
        and subj_asset.get("path")
        and Path(subj_asset["path"]).is_file()
        and any(s.get("use_input_image") for s in timeline_shots)
    ):
        try:
            _report(76, "阶段 3/4 · 预渲染人物骨骼与口型序列")
            from .character_anim import ArticulatedSpeaker

            speaker = ArticulatedSpeaker(
                Path(subj_asset["path"]),
                face_rig=subj_asset.get("face_rig"),
                theme=plan.get("theme"),
                target_height=460,
            )
            actor_frames_root = work_dir / "actor_frames"
            rendered_shots: list[str] = []
            for s_idx, tshot in enumerate(timeline_shots):
                if not tshot.get("use_input_image"):
                    continue
                af_meta = speaker.render_shot_frames(
                    actor_frames_root / tshot["id"],
                    duration=float(tshot["duration"]),
                    fps=fps,
                    speech_drive=tshot.get("speech_drive") or [],
                    anchors=tshot.get("anchors") or {},
                    shot_index=s_idx,
                )
                tshot["actor_frames"] = af_meta
                rendered_shots.append(tshot["id"])
            articulated_summary = {
                "enabled": True,
                "method": speaker.fit_report.get("method", "dwpose-133"),
                "shots": rendered_shots,
            }
        except Exception as exc:
            raise RuntimeError(f"讲解员骨骼绑定或渲染失败：{exc}") from exc

    timeline = {
        "topic": topic,
        "title": plan["title"],
        "genre": plan.get("genre", "science"),
        "width": WIDTH,
        "height": HEIGHT,
        "fps": fps,
        "safeArea": SAFE_AREA,
        "theme": plan["theme"],
        "total_duration": round(total_duration, 4),
        "master_wav": str(master_wav),
        "out_mp4": str(out_mp4),
        "shared_base_path": str(shared_base_path) if shared_base_path else None,
        "assets": assets_full,
        "shots": timeline_shots,
    }
    timeline_path = work_dir / "timeline.json"
    timeline_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")

    # Stage 4: Dual-layer HTML+SVG 24fps CDP render + FFmpeg mux
    mark_stage("assembly")
    _report(78, "阶段 4/4 · 启动浏览器逐帧渲染")

    def _on_render_evt(evt: dict[str, Any]) -> None:
        frame = int(evt.get("frame") or 0)
        tot = max(1, int(evt.get("totalFrames") or 1))
        if evt.get("muxing"):
            _report(99, f"阶段 4/4 · FFmpeg 封装音画成片 ({tot}/{tot} 帧)")
        else:
            s_i = evt.get("shotIdx")
            s_tot = evt.get("totalShots")
            shot_part = f" · 第 {s_i}/{s_tot} 镜" if s_i and s_tot else ""
            _report(78 + int(20 * frame / tot), f"阶段 4/4 · 逐帧渲染画面 ({frame}/{tot} 帧{shot_part})")

    render_payload: dict[str, Any] = {"timelinePath": str(timeline_path)}
    if progress_cb is not None:
        render_payload["emitProgress"] = True
    render_res = _render_queued(render_payload, _on_render_evt if progress_cb is not None else None, _report, 78)

    if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"Rendered MP4 missing or empty: {out_mp4}")

    mp4_sha = sha256_bytes(out_mp4.read_bytes())
    evidence = {
        "model": MODEL_ID,
        "actual_model": MODEL_ID,
        "provider": provider,
        "voice": shot_audio_records[0]["voice"],
        "topic": topic,
        "tts_engine": tts_engine,
        "fps": fps,
        "width": WIDTH,
        "height": HEIGHT,
        "total_duration": total_duration,
        "total_frames": render_res.get("totalFrames"),
        "image_mode": effective_image_mode,
        "requested_image_mode": image_mode,
        "diagram_layout": layout,
        "auto_stride": binding,
        "articulated_speaker": articulated_summary,
        "shared_base_used": bool(shared_base_path),
        "out_mp4": str(out_mp4),
        "mp4_sha256": mp4_sha,
        "storyboard_path": str(plan_path),
        "timeline_path": str(timeline_path),
        "llm_calls": all_llm_calls,
        "qa_summary": qa_summary,
        "stage_seconds": {**timings, "queue": render_res["queueSec"], "render": render_res["processSec"]},
        **({"planning_parallel": planning_parallel} if planning_parallel else {}),
        "render_stats": render_res,
    }
    evidence_path = work_dir / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    _report(100, "已完成")
    return evidence


def edit_existing_run(
    source_dir: Path,
    shot_notes: dict[str, str],
    out_mp4: Path,
    *,
    max_repairs: int = 2,
    run_l2: bool = True,
    run_l3: bool = False,
    public_vision: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Selectively revise 1+ shots from a previous run without re-running TTS or untouched shots."""
    def _report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(max(0, min(100, int(pct))), stage)
            except Exception:
                pass

    _report(8, "阶段 1/3 · 读取原工程与时间轴")
    src_dir = Path(source_dir).expanduser().resolve()
    src_timeline_path = src_dir / "timeline.json"
    src_plan_path = src_dir / "storyboard.json"
    if not src_timeline_path.is_file() or not src_plan_path.is_file():
        raise FileNotFoundError(f"Source run missing timeline.json or storyboard.json: {src_dir}")
    if not shot_notes:
        raise ValueError("At least one shot fix note must be provided.")

    timeline = json.loads(src_timeline_path.read_text(encoding="utf-8"))
    plan = json.loads(src_plan_path.read_text(encoding="utf-8"))
    plan_by_id = {s["id"]: s for s in plan["shots"]}
    tl_by_id = {s["id"]: s for s in timeline["shots"]}

    unknown = [sid for sid in shot_notes if sid not in tl_by_id]
    if unknown:
        raise ValueError(f"Unknown shot_id(s) for edit: {unknown}. Available: {list(tl_by_id)}")

    out_mp4 = Path(out_mp4).expanduser().resolve()
    work_dir = out_mp4.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    shots_dir = work_dir / "shots"
    shots_dir.mkdir(exist_ok=True)

    # Copy shared_base and untouched shots into work_dir if writing to a new directory
    shared_base_code: str | None = None
    shared_base_dst: Path | None = None
    if timeline.get("shared_base_path"):
        sb_src = Path(timeline["shared_base_path"])
        if sb_src.is_file():
            shared_base_code = sb_src.read_text(encoding="utf-8")
            shared_base_dst = shots_dir / "shared_base.js"
            if sb_src.resolve() != shared_base_dst.resolve():
                shutil.copy2(sb_src, shared_base_dst)

    for s in timeline["shots"]:
        src_code = Path(s["code_path"])
        dst_code = shots_dir / f"{s['id']}.js"
        if src_code.resolve() != dst_code.resolve():
            shutil.copy2(src_code, dst_code)
        s["code_path"] = str(dst_code)

    if src_plan_path.resolve() != (work_dir / "storyboard.json").resolve():
        shutil.copy2(src_plan_path, work_dir / "storyboard.json")

    all_llm_calls: list[dict[str, Any]] = []
    qa_summary: list[dict[str, Any]] = []

    def _edit_one(sid: str, note: str) -> dict[str, Any]:
        _report(20, f"阶段 2/3 · AI 精修镜头代码 ({sid})")
        s_tl = tl_by_id[sid]
        s_plan = plan_by_id.get(sid) or {}
        prev_code = Path(s_tl["code_path"]).read_text(encoding="utf-8")
        (shots_dir / f"{sid}.before_edit.js").write_text(prev_code, encoding="utf-8")

        ctx_template = {
            "duration": s_tl["duration"],
            "fps": timeline.get("fps", 24),
            "width": timeline.get("width", WIDTH),
            "height": timeline.get("height", HEIGHT),
            "safeArea": timeline.get("safeArea", SAFE_AREA),
            "theme": timeline["theme"],
            "anchors": s_tl["anchors"],
            "words": s_tl.get("words") or [],
            "speechDrive": s_tl.get("speech_drive") or [],
            "assets": timeline.get("assets", {}) if s_tl.get("use_input_image") else {},
            "trackSpec": _track_spec(plan, s_plan),
            "shotStart": s_tl.get("start_s", 0.0),
            "lastShot": sid == timeline["shots"][-1]["id"],
        }
        edited_code, edit_meta = edit_shot_code(
            shot_id=sid,
            previous_code=prev_code,
            edit_note=note,
            narration=s_tl["narration"],
            duration=s_tl["duration"],
            anchors=s_tl["anchors"],
            cues=s_tl["cues"],
            safe_area=timeline.get("safeArea", SAFE_AREA),
            shared_base_code=shared_base_code,
        )
        allow_l3 = bool(run_l3 and (not (s_tl.get("use_input_image") or plan.get("diagram")) or public_vision))
        return _heal_existing_code(
            shot_id=sid,
            initial_code=edited_code,
            initial_meta=edit_meta,
            ctx_template=ctx_template,
            cues=s_tl["cues"],
            narration=s_tl["narration"],
            visual_brief=f"{s_plan.get('visual_brief', '')}\n[定向精修要求]: {note}",
            shared_base_code=shared_base_code,
            shots_dir=shots_dir,
            max_repairs=max_repairs,
            run_l2=run_l2,
            run_l3=allow_l3,
            on_shot_state=lambda st, _sid=sid: _report(
                55 if st == "已完成" else 42,
                f"阶段 2/3 · 精修镜头 {_sid} ({st})",
            ),
        )

    with ThreadPoolExecutor(max_workers=min(4, len(shot_notes))) as pool:
        futs = {pool.submit(_edit_one, sid, note): sid for sid, note in shot_notes.items()}
        for fut in as_completed(futs):
            res = fut.result()
            all_llm_calls.extend(res["llm_calls"])
            qa_summary.append(
                {
                    "shot_id": res["shot_id"],
                    "qa_passed": res["qa_passed"],
                    "repairs_used": res["repairs_used"],
                    "history": res["qa_history"],
                }
            )

    timeline["out_mp4"] = str(out_mp4)
    timeline["shared_base_path"] = str(shared_base_dst) if shared_base_dst else None
    timeline_path = work_dir / "timeline.json"
    timeline_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")

    _report(65, "阶段 3/3 · 启动浏览器逐帧渲染")

    def _on_edit_render(evt: dict[str, Any]) -> None:
        frame = int(evt.get("frame") or 0)
        tot = max(1, int(evt.get("totalFrames") or 1))
        if evt.get("muxing"):
            _report(99, f"阶段 3/3 · FFmpeg 封装音画成片 ({tot}/{tot} 帧)")
        else:
            _report(65 + int(33 * frame / tot), f"阶段 3/3 · 重新逐帧渲染成片 ({frame}/{tot} 帧)")

    edit_render_payload: dict[str, Any] = {"timelinePath": str(timeline_path)}
    if progress_cb is not None:
        edit_render_payload["emitProgress"] = True
    render_res = _render_queued(edit_render_payload, _on_edit_render if progress_cb is not None else None, _report, 65)
    if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"Edited MP4 missing or empty: {out_mp4}")

    mp4_sha = sha256_bytes(out_mp4.read_bytes())
    evidence = {
        "mode": "edit",
        "source_dir": str(src_dir),
        "edited_shots": shot_notes,
        "model": MODEL_ID,
        "topic": timeline.get("topic", ""),
        "fps": timeline.get("fps", 24),
        "width": timeline.get("width", WIDTH),
        "height": timeline.get("height", HEIGHT),
        "total_duration": timeline.get("total_duration"),
        "total_frames": render_res.get("totalFrames"),
        "shared_base_used": bool(shared_base_dst),
        "out_mp4": str(out_mp4),
        "mp4_sha256": mp4_sha,
        "timeline_path": str(timeline_path),
        "llm_calls": all_llm_calls,
        "qa_summary": qa_summary,
        "render_stats": render_res,
    }
    (work_dir / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    _report(100, "已完成")
    return evidence
