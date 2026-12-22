"""Studio SVG layer and bone drivers, with explicit model routing."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from motion.settings import render_env
from .astra_route import post_studio_json, MODEL as TEXT, ENDPOINT as TEXT_ENDPOINT, KEY_ENV, PROVIDER
from .astra_route import VISION_MODEL as VISION, VISION_PROVIDER, VISION_KEY_ENV, VISION_ENDPOINT as ENDPOINT


def digest(data):
    return hashlib.sha256(data).hexdigest()


def request(stage, messages, *, max_tokens=None):
    model = {'vision': VISION, 'audit': VISION, 'director': TEXT}[stage]
    is_director = stage == 'director'
    endpoint = TEXT_ENDPOINT if is_director else ENDPOINT
    env_name = KEY_ENV if is_director else VISION_KEY_ENV
    provider = PROVIDER if is_director else VISION_PROVIDER
    token = os.environ.get(env_name, '')
    if not token or not re.fullmatch(r'[!-~]+', token) or '"' in token or chr(92) in token:
        raise RuntimeError(f'{provider} authentication unavailable. Stop the job.')
    if is_director:
        payload_dict = dict(
            model=model,
            messages=messages,
            stream=False,
            max_tokens=max_tokens or 21000,
            response_format={'type': 'json_object'},
            temperature=0.25,
        )
    else:
        payload_dict = dict(
            model=model,
            messages=messages,
            stream=False,
            enable_thinking=False,
            max_tokens=max_tokens or 2400,
        )
    body = json.dumps(payload_dict, ensure_ascii=False)
    # Keep credentials, prompts and media off the command line and disable redirects.
    payload = post_studio_json(body, token, 150)
    actual = payload.get('model')
    if not isinstance(actual, str) or not re.fullmatch(re.escape(model)+r'(?:-\d{4,8})?',actual,re.I):
        raise RuntimeError(f'{stage} did not return the requested model. No fallback.')
    choice = payload['choices'][0]
    if choice.get('finish_reason')!='stop':
        raise RuntimeError(f"{stage} response incomplete ({choice.get('finish_reason')}) model={actual} output_chars={len(choice['message'].get('content') or '')}")
    text = choice['message']['content'].strip()
    parsed = json.loads(re.sub(r'^' + chr(96)*3 + r'(?:json)?\s*|\s*' + chr(96)*3 + '$', '', text))
    if not isinstance(parsed,dict):
        raise ValueError('Expected one JSON object')
    return parsed, dict(stage=stage,provider=provider,requested=model,actual=actual,
                        request_sha256=digest(body.encode()),response_sha256=digest(text.encode()),
                        completion_tokens=(payload.get('usage') or {}).get('completion_tokens'))


def run_svg_layers(svg: bytes, dest: Path, *, prompt, kind, aspect, duration, background, audio,
                   director=None, analysis=None):
    """Direct existing vector layers with the pinned text model, then export locally."""
    from . import svg_motion_ai as motion
    from .io import write_json
    from .render import synth
    from .foley import synth_foley_score

    if director is None and motion.MODEL != TEXT:
        raise ValueError("Unexpected SVG director")
    dispatch = motion.direct_svg_motion_with_gpt if director is None else director.direct_layers
    plan, route = dispatch(svg, prompt=prompt, duration=duration, aspect=aspect, bg_style=background,
                           kind=kind, analysis=analysis)
    expected = TEXT if director is None else director.MODEL
    pattern = re.escape(expected) + (r"(?:-\d{4,8})?" if director is None else "")
    if (not re.fullmatch(pattern, route["actual"])
            or route["requested"] != expected or not route["response_sha256"] or not route["request_sha256"]):
        raise ValueError("Missing SVG director evidence")
    write_json(dest / "route.json", route)
    if kind == "human":
        from .svg_portrait import framing, stage_portrait
        summary = motion.summarize_svg_for_director(svg, analysis=analysis)
        profile = framing(svg, summary)
        if profile:
            import copy
            from .svg_portrait import choreograph
            original = copy.deepcopy(plan)
            stage_portrait(plan, profile)
            choreograph(plan, summary, prompt, duration)
            write_json(dest / "director.json", original)
    write_json(dest / "motion.json", plan)
    fmt = "webm" if background == "transparent" else "mp4"
    film = dest / f"film.{fmt}"
    silent = dest / f"silent.{fmt}"
    stats = motion.render_svg_motion_video(svg, plan, silent, duration=duration, fps=30,
                                           aspect=aspect, bg_style=background, fmt=fmt)
    if audio == "none":
        silent.replace(film)
    else:
        wav = dest / "audio.wav"
        if audio == "score":
            synth(wav, duration, None)
        elif plan.get("dynamics", {}).get("jump"):
            from .svg_portrait import FlightSound
            synth_foley_score(wav, duration, score_obj=FlightSound(plan, duration))
        else:
            synth_foley_score(wav, duration, beacon={"time": duration * .52})
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(silent), "-i", str(wav),
                        "-c:v", "copy", "-c:a", "libopus" if fmt == "webm" else "aac",
                        "-t", str(duration), str(film)], env=render_env(), check=True)
        silent.unlink()
    return film, dict(route=route, total_duration=stats["duration"], total_frames=stats["frames"],
                      fps=stats["fps"], render_stats=stats, video_sha256=digest(film.read_bytes()))


def _check_human_binding(report, rig, dest):
    """Gate the Studio full-body human preset before direction or encoding."""
    from .io import write_json

    errors = []
    if any(note.startswith("Opaque canvas") for note in report.get("notes", [])):
        errors.append("背景仍不透明，请移除背景")
    if report.get("method") != "dwpose-133":
        errors.append("DWPose 未识别到完整关节，请提供单人全身图")
    if report.get("facing") != "front":
        errors.append("未确认正面朝向，请使用正面站姿")
    feet = sorted(report.get("foot_candidates", []))
    # DWPose reports matched_feet=2 even when the silhouette has only one contact.
    bones = rig["bones"]
    ankles = sorted(bones[name]["end"][0] for name in ("hind_shin", "fore_shin"))
    if len(feet) != 2 or report.get("matched_feet") != 2:
        errors.append("未识别到两个独立脚底，请确保双脚分开且完整可见")
    elif not (ankles[0] < (feet[0] + feet[1]) / 2 < ankles[1]
              and all(abs(x - foot) <= (feet[1] - feet[0]) / 2 for x, foot in zip(ankles, feet))):
        errors.append("脚踝与脚底定位不一致，请使用无遮挡的自然站姿")
    report["preflight"] = dict(passed=not errors, errors=errors, ankle_x=ankles)
    if errors:
        write_json(dest / "binding.json", report)
        raise ValueError("人物骨骼检查未通过，已停止生成。" + "。".join(errors))


def run_svg_rig(svg, dest, *, prompt, kind, aspect, duration, background, audio,
                   director=None, analysis=None):
    """Local joint fitting and skinning, with model-directed bone tracks."""
    from .autobind import fit
    from .io import write_json
    from .rig import preset, check_rig
    dest = Path(dest).resolve()
    rig = preset(kind)
    report = fit(svg, rig)
    if kind == "human":
        _check_human_binding(report, rig, dest)
    if kind == "human" and re.search(r"头发|发梢|长发|hair", prompt, re.I):
        from .rig import ensure_hair_spring_bone
        ensure_hair_spring_bone(rig)
    check_rig(rig)
    write_json(dest / "rig.json", rig)
    write_json(dest / "binding.json", report)
    system = (
        "你是二维骨骼动画导演。根据用户的动作描述编排骨骼与镜头，仅返回 JSON 对象。"
        "score 是关键帧对象数组，每帧须有 t（秒）、x（逻辑舞台中心480）、camera（水平偏移）、"
        "zoom（倍率0.94到1.06）、lift（向上像素）、gesture（固定为0，该通道会额外触发整套抬臂预设，所有动作仅用显式骨骼轨道）。舞台960x540，角色高度270。"
        "bone_tracks 是骨名到 [[秒数,相对静止姿势旋转角度],...] 的映射，骨骼继承父级旋转，正值顺时针。"
        "至少一个关节有实际动作。所有轨道时间从0开始，严格递增，到指定秒数结束。"
        "避免穿模和大幅扭曲，包含准备、击点、停留与收回。人物脚底保持稳定。"
    )
    context = dict(prompt=prompt, duration=duration, aspect=aspect, kind=kind,
                   bones={k: {f: b[f] for f in ("parent", "start", "end")} for k, b in rig["bones"].items()})
    if analysis:
        context["recognition"] = analysis
    if director is None:
        data, route = request("director", [dict(role="system", content=system),
                                           dict(role="user", content=json.dumps(context, ensure_ascii=False))])
    else:
        data, route = director.direct_bones(context)
        if (route.get("requested") != director.MODEL or route.get("actual") != director.MODEL
                or not route.get("request_sha256") or not route.get("response_sha256")):
            raise ValueError("Missing bone director evidence")
    write_json(dest / "route.json", route)
    tracks = data["bone_tracks"]
    if not tracks or set(tracks) - set(rig["bones"]) or data["score"][-1]["t"] != duration:
        raise ValueError("骨骼名称或编排时长与任务不符")
    if any(row["gesture"] != 0 for row in data["score"]):
        raise ValueError("动作包含额外的预设手势，已停止")
    if any(not .94 <= row["zoom"] <= 1.06 for row in data["score"]):
        raise ValueError("镜头缩放超出安全范围")
    return _export_rig(dest, data, route, report, kind=kind, prompt=prompt, aspect=aspect,
                       background=background, audio=audio)


def run_basic(svg, dest, *, action, kind, duration, aspect, background, audio):
    """Build an editable take without vision inference or a generative director."""
    from . import presets
    from .io import write_json
    from .svg_motion_ai import ASPECT_SIZES

    dest = Path(dest).resolve()
    rig, report = presets.bind(svg, kind)
    write_json(dest / "rig.json", rig)
    w, h = ASPECT_SIZES[aspect]
    sw, sh = report["sample_size_px"]
    bottom = report["visible_bounds_px"][3]
    # Keep the feet on the visible baseline and reserve headroom for the arc.
    actor_height = min(338, 540 * w/h * .82 * sh/sw)
    seated = report.get("profile") == "front-paws" and action == "hop"
    data = presets.choreography(kind, action, duration, actor_height, seated=seated)
    data.update(actor_height=actor_height, foot_anchor=bottom/sh, ground=452, motes=False)
    if seated:
        data["seated_profile"] = dict(surface="actor.svg", **{
            k: report[k] for k in ("front_paws", "box", "rear_side")})
        data.update(foot_anchor=1, actor_height=actor_height * (bottom-report["visible_bounds_px"][1])/sh)
        report.update(binding="front-paw-mesh", surface="actor.svg")
    write_json(dest / "binding.json", report)
    route = dict(provider="unlimited-motion", stage="basic", preset=action,
                 upstream_revision=presets.REVISION, solver="classic")
    write_json(dest / "route.json", route)
    return _export_rig(dest, data, route, report, kind=kind, prompt="", aspect=aspect,
                       background=background, audio=audio)


def _export_rig(dest, data, route, report, *, kind, prompt, aspect, background, audio):
    from .io import write_json
    from .look import _layers_for
    from .render import Stage, encode
    from .seated import bind_seated
    from .svg_motion_ai import ASPECT_SIZES

    transparent = background == "transparent"
    w, h = ASPECT_SIZES[aspect]
    layers = _layers_for(background, "full", dest, None)
    if background == "dark":
        (dest / "dark.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540"><rect width="960" height="540" fill="#141624"/></svg>')
        layers = [{"asset": "dark.svg", "depth": 0}]
    spec = dict(version=1, width=w, height=h, fps=30, actor_height=270, ground=412,
                foot_anchor=.97, transparent_bg=transparent, ground_shadow=not transparent,
                layers=layers, audio=audio, score=data["score"], bone_tracks=data["bone_tracks"])
    if route.get("stage") == "basic":
        spec.update(data)
        for layer in layers:
            if Path(layer["asset"]).is_absolute():
                layer["asset"] = str(Path(layer["asset"]).relative_to(dest))
    elif bind_seated(dest, spec, kind, prompt):
        report.update(method="seated", surface="reference.png")
        write_json(dest / "binding.json", report)
    write_json(dest / "take.json", spec)
    fmt = "webm" if transparent else "mp4"
    film = dest / ("film." + fmt)
    stats = encode(Stage(dest), film, 30, audio=audio != "none", fmt=fmt)
    return film, dict(route=route, binding=report["method"], total_duration=stats["duration"],
                      total_frames=stats["frames"], fps=30, render_stats=stats,
                      video_sha256=digest(film.read_bytes()))


def run_svg_drivers(svg, dest, driver, progress, **options):
    action = options.pop("preset", None)
    if action is not None:
        if driver != "rig" or options.get("director") or options.get("analysis") is not None:
            raise ValueError("基础模式仅支持预设骨骼动作")
        progress("Unlimited Motion · 轮廓绑定与预设动作渲染")
        return run_basic(svg, dest, action=action,
                         **{k: options[k] for k in ("kind", "duration", "aspect", "background", "audio")})
    label = "本地 Qwen3-VL" if options.get("director") else "GPT-6.3"
    if driver == "gpt":
        progress(label + " 图层编排与渲染")
        return run_svg_layers(svg, dest, **options)
    if driver not in ("rig", "both") or options["kind"] == "multi-object":
        raise ValueError("不支持该动效驱动")
    progress("检查人物朝向、双脚定位并编排关节动作" if options["kind"] == "human" else "绑定骨骼点与编排关节动作")
    if driver == "rig":
        return run_svg_rig(svg, dest, **options)
    for name in ("rig", "layers"):
        (dest / name).mkdir()
    (dest / "rig" / "actor.svg").write_bytes(svg)
    right, rig_meta = run_svg_rig(svg, dest / "rig", **options)
    progress(f"生成 {label} 图层版")
    left, meta = run_svg_layers(svg, dest / "layers", **options)
    progress("合成双路对比")
    film = dest / left.name
    alpha = film.suffix == ".webm"
    decoder = ["-c:v", "libvpx-vp9"] if alpha else []
    encoder = (["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0", "-crf", "24", "-b:v", "0"]
               if alpha else ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"])
    subprocess.run(["ffmpeg", "-v", "error", *decoder, "-i", str(left), *decoder, "-i", str(right),
                    "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]", "-map", "0:a?",
                    "-c:a", "copy", *encoder, str(film)], env=render_env(), check=True)
    return film, dict(layers=meta, rig=rig_meta, total_duration=meta["total_duration"],
                      total_frames=meta["total_frames"], fps=30, video_sha256=digest(film.read_bytes()))
