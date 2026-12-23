"""Render verified motion plans without model selection or network requests."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import subprocess
from motion.settings import render_env

def digest(data):
    return hashlib.sha256(data).hexdigest()

def render_layers(svg, dest, plan, route, *, prompt, kind, aspect, duration, background, audio, analysis=None):
    from . import svg_motion_ai as motion
    from unlimited_motion.io import write_json
    from .render import synth
    from .foley import synth_foley_score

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
    from unlimited_motion.io import write_json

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

def bind_rig(svg, dest, *, kind, prompt):
    from .autobind import fit
    from unlimited_motion.io import write_json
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
    return rig, report


def render_bones(dest, data, route, report, rig, *, duration, kind, prompt, aspect, background, audio):
    from unlimited_motion.io import write_json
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
    from unlimited_motion.io import write_json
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
    from unlimited_motion.io import write_json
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
