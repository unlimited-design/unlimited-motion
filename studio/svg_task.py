"""Studio SVG jobs with independent conversion, perception, direction and rendering."""
import base64
from pathlib import Path
from threading import Lock

from PIL import Image, ImageOps
from motion.io import raster, svg_tree, write_json
from motion.svg_drivers import run_svg_drivers
from .cloud_config import configuration_errors

# The renderer holds full RGBA frames during encoding.
_RENDER_LOCK = Lock()
OPTIONS = {
    "illustration_model": ("seedream-4.5",),
    "driver": ("gpt", "rig", "both"),
    "kind": ("human", "animal", "object", "multi-object"),
    "style": ("Q版可爱卡通", "扁平绘本插画", "清新赛璐璐", "极简几何矢量"),
    "engine": ("qianfan", "gpt-6.3", "mlx-q8"),
    "recognizer": ("structure", "local", "openrouter"),
    "planner": ("openrouter", "local", "basic", "agent"),
    "aspect": ("9:16", "3:4", "1:1", "16:9"),
    "background": ("studio", "dark", "mountain", "transparent"),
    "audio": ("foley", "score", "none"),
}


def _parse(body, *, preview=False):
    cfg = {k: body.get(k, values[0]) for k, values in OPTIONS.items()}
    if any(cfg[k] not in values for k, values in OPTIONS.items()):
        raise ValueError("SVG 动效参数无效")
    if cfg["planner"] == "basic":
        from motion.presets import PRESETS
        if cfg["kind"] not in PRESETS:
            raise ValueError("基础模式仅支持单个主体")
        if body.get("driver", "rig") != "rig" or cfg["recognizer"] != "structure":
            raise ValueError("基础模式使用轮廓绑定和骨骼驱动，请关闭 AI 图层识别")
        choices = PRESETS[cfg["kind"]]
        action = body.get("preset")
        if not isinstance(action, str) or action not in choices:
            raise ValueError("请选择该主体支持的基础动作")
        if body.get("topic") and body["topic"] != choices[action]:
            raise ValueError("基础模式仅支持所选预设，请用 AI 编排自定义描述")
        cfg.update(driver="rig", preset=action, preset_label=choices[action],
                   engine=body.get("engine", "mlx-q8"))
    elif "preset" in body:
        raise ValueError("AI 编排不能同时指定基础动作")
    if cfg["planner"] == "agent":
        cfg.update(audio=body.get("audio", "score"), background=body.get("background", "mountain"))
        if (cfg["kind"] == "multi-object" or cfg["recognizer"] != "structure"
                or body.get("driver", "rig") != "rig"):
            raise ValueError("Agent Skill 使用单主体和本地骨骼绑定")
        if cfg["audio"] not in ("score", "none") or cfg["background"] != "mountain":
            raise ValueError("原版 Skill 使用内置场景和配乐或静音")
        if not isinstance(body.get("topic"), str) or len(body["topic"]) > 2000:
            raise ValueError("请使用 2000 字以内的动效描述")
        cfg.update(driver="rig", auto=body.get("auto") is True)
    if cfg["kind"] == "multi-object" and cfg["driver"] != "gpt":
        raise ValueError("多物品仅支持独立图层动效")
    duration = body.get("duration")
    if type(duration) is not int or not 1 <= duration <= 15:
        raise ValueError("时长须为 1–15 的整数秒")
    suffix = Path(str(body.get("image_name", ""))).suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".svg") or (not preview and not body.get("image_b64")):
        raise ValueError("请上传 PNG、JPG 或 SVG")
    if cfg["planner"] != "basic" and not str(body.get("topic") or "").strip():
        raise ValueError("请填写动效描述")
    stylize = body.get("stylize") is True and suffix != ".svg"
    if suffix == ".svg":
        cfg["engine"] = "import"
    return dict(cfg, duration=duration, stylize=stylize, suffix=suffix,
                remove_bg=suffix != ".svg" and body.get("remove_bg") is True)


def services(cfg):
    """Describe exactly the material sent to each selected external stage."""
    scopes = []

    def add(scope, name, data, key="OPENROUTER_API_KEY", image=True):
        scopes.append(dict(id=scope, name=name, data=data, key=key, image=image))

    if cfg["stylize"]:
        add("svg-seedream", "OpenRouter · Seedream 4.5", "原图、画风和插画指令")
    if cfg["engine"] == "qianfan":
        add("svg-qianfan", "千帆 · Unlimited-SVG", "预处理后的参考图或分块图片", "QIANFAN_API_KEY")
    elif cfg["engine"] == "gpt-6.3":
        add("svg-vector", "OpenRouter · GPT-6.3 转换", "预处理后的参考图或分块图片")
    if cfg["recognizer"] == "openrouter":
        add("svg-recognition", "OpenRouter · GPT-6.3 图层识别", "SVG 预览图、图层摘要和动作描述")
    if cfg["planner"] == "openrouter":
        add("svg-director", "OpenRouter · GPT-6.3 动效编排", "动作描述、图层识别结果、矢量或骨骼摘要", image=False)
    if cfg["planner"] == "agent":
        add("agent-director", "Codex CLI · Unlimited Motion Skill",
            "动作描述、时长、画幅、主体类型和关节名称等参数。此步骤不发送图片或 SVG。", None, False)
    return scopes


def preflight(body):
    cfg = _parse(body, preview=True)
    scopes = services(cfg)
    errors = configuration_errors(s["key"] for s in scopes)
    if cfg["planner"] == "agent":
        from . import agent_director
        errors.extend(agent_director.prerequisites())
    if cfg["engine"] == "mlx-q8":
        from motion import metal
        errors.extend(metal.prerequisites())
    if "local" in (cfg["recognizer"], cfg["planner"]):
        from . import local_model
        errors.extend(local_model.prerequisites())
    return dict(services=scopes, errors=errors)


def validate(body):
    cfg = _parse(body)
    scopes = services(cfg)
    approved = body.get("approved_services")
    if scopes and (body.get("cloud_consent") is not True or not isinstance(approved, list)
                   or not all(s["id"] in approved for s in scopes)):
        raise ValueError("请逐项授权本次云端服务 " + "、".join(s["name"] for s in scopes))
    errors = preflight(body)["errors"]
    if errors:
        raise ValueError("。".join(errors))
    return cfg


def _trace_single(reference, progress):
    """Retry incomplete single-subject SVG responses with smaller copies of the same input."""
    from motion import api, backend
    config = api.Config.for_qianfan()
    attempts = []
    for side in (None, 768, 384):
        source = reference
        if side:
            progress(f"千帆未返回完整 SVG，使用 {side}px 参考图重试")
            source = reference.with_name(f"retry-{side}.png")
            with Image.open(reference) as image:
                image.thumbnail((side, side), Image.Resampling.LANCZOS)
                image.save(source)
        attempts.append(source.name)
        try:
            data, meta = backend.trace(source, "qianfan", api_config=config)
        except ValueError as exc:
            if "complete self-contained SVG" not in str(exc):
                raise
            continue
        return data, dict(meta, reference_attempts=attempts)
    raise ValueError("千帆三次均未返回完整 SVG。可改选 GPT-6.3 分层转换，或导入已有 SVG。")


def _convert(src, dest, cfg, progress=lambda _: None):
    from motion import svg_motion_ai
    from motion.actor import prepare_reference

    engine, kind = cfg["engine"], cfg["kind"]
    if engine == "import":
        return src.read_bytes(), {"source": "import"}
    if engine not in OPTIONS["engine"]:
        raise ValueError("未知 SVG 转换引擎")
    reference = dest / "reference.png"
    # The reference mask is in padded square coordinates. Human rig fitting
    # and rendering both use the cleaned SVG's own viewBox and alpha.
    mask_name = "reference-matte.png" if kind == "human" or cfg.get("planner") == "basic" else "matte.png"
    prepare_reference(src, reference, dest / mask_name, remove_background=cfg["remove_bg"])
    if kind == "multi-object":
        return svg_motion_ai.image_to_svg_tiled(
            reference, engine=engine, kind=kind, max_tiles=24,
            per_object=True, progress=progress,
        )
    if engine == "mlx-q8":
        from motion import backend
        progress("本地 Unlimited-SVG MLX Q8 矢量转换")
        return backend.trace(reference, engine)
    if engine == "qianfan":
        return _trace_single(reference, progress)
    svg, meta, route = svg_motion_ai.image_to_svg_with_gpt(reference, kind=kind)
    write_json(dest / "svg-route.json", route)
    return svg, meta


def _check_raster(src):
    """Normalize the primary frame of multi-picture JPEGs without modifying the upload."""
    with Image.open(src) as im:
        if im.format not in ("PNG", "JPEG", "MPO"):
            raise ValueError(f"文件实际格式为 {im.format}，请导出为 PNG 或 JPG 后上传")
        if im.width * im.height > 25_000_000:
            raise ValueError(f"图片尺寸 {im.width}×{im.height}，超过 2500 万像素，请缩小后上传")
        if im.format != "MPO":
            im.verify()
            return src
        im.seek(0)
        frame = ImageOps.exif_transpose(im).convert("RGB")
    frame.info.clear()
    primary = src.with_name("primary.jpg")
    frame.save(primary, "JPEG", quality=95)
    return primary


def run(body, cfg, dest, progress):
    raw = base64.b64decode(body["image_b64"].split(",")[-1], validate=True)
    if not 0 < len(raw) <= 12 * 1024**2:
        raise ValueError("图片大小须在 12 MB 以内")
    src = dest / ("input" + cfg["suffix"])
    if cfg["engine"] == "import":
        svg_tree(raw)
    src.write_bytes(raw)
    if cfg["engine"] != "import":
        src = _check_raster(src)
    if cfg["stylize"]:
        from motion.gateway import inline_image
        from motion.gateway import CreateGatewayClient, SEED
        progress("生成插画 · " + cfg["illustration_model"])
        model = cfg["illustration_model"]
        ref = inline_image(src)
        src = dest / "illustration.png"
        brief = f"将参考图转换为{cfg['style']}，保留主体、数量、外观和构图，主体完整分离，纯色背景，无字。"
        if cfg["kind"] == "human" and cfg["driver"] in ("rig", "both"):
            brief = (f"根据参考人物画一张{cfg['style']}单人正面全身角色立绘。保持人脸辨识度、原有发型发色和服装颜色。"
                     "补全缺失的身体和鞋子。自然站立，头顶和两脚完整可见，人物占画面高度约85%，上下留白。"
                     "四至五头身，双手离开躯干向两侧自然斜下伸展，腿脚明显分开，长发发梢在肩外。"
                     "正视图、纯白背景、无阴影、无文字、无道具，简洁扁平色块和清晰轮廓。")
        if cfg["kind"] == "multi-object":
            brief = (f"将参考图的所有独立主体画成一张{cfg['style']}矢量贴纸素材表，保留主体数量、外观、颜色及相对顺序。"
                     "每件物品独立完整，按规整行列均匀排列在纯白背景上，物品之间留至少半个物品宽度的纯白间隔。"
                     "完全分离、不能接触遮挡，四周留白。简洁纯色块，深色闭合外轮廓，无文字、投影、场景、地面、边框和装饰。")
        result = CreateGatewayClient().generate_image(
            brief,
            model=model, aspect_ratio=cfg["aspect"], reference_urls=[ref],
            dest_path=src)
        if result.get("model") != SEED:
            raise ValueError("插画模型不匹配，已停止")
        write_json(dest / "illustration.json", {"model": result["model"], "task_id": result.get("task_id")})
    progress("准备 SVG 图层")
    svg, meta = _convert(src, dest, cfg, progress)
    svg_tree(svg)
    if cfg["engine"] == "mlx-q8" or cfg["recognizer"] != "structure" or (
            cfg["driver"] in ("rig", "both") and (cfg["kind"] == "human" or cfg["remove_bg"])):
        progress("清理 SVG 背景并收紧画布")
        # Inference can paint an opaque square back onto an already matted input.
        from motion.svg_cleanup import _strip_backdrop_and_tighten_viewbox
        svg, cleanup = _strip_backdrop_and_tighten_viewbox(svg)
        meta["rig_cleanup"] = cleanup
    if cfg["kind"] == "multi-object":
        from motion.svg_motion_ai import summarize_svg_for_director
        if len(summarize_svg_for_director(svg)["layers"]) < 2:
            raise ValueError("未分离出多个图层，请用物品间有间隔的图片，或导入带独立分组 ID 的 SVG")
    (dest / "actor.svg").write_bytes(svg)
    raster(svg, 480, 600).save(dest / "preview.png")
    write_json(dest / "vector.json", meta)
    topic = cfg.get("preset_label") or body["topic"]
    if cfg["planner"] == "agent":
        from . import agent_workflow
        return agent_workflow.preview(dest, cfg, topic, progress)
    if cfg["planner"] != "basic":
        from . import svg_models
    analysis = None
    if cfg["recognizer"] != "structure":
        progress("图层识别 · " + ("本地 Qwen3-VL" if cfg["recognizer"] == "local" else "GPT-6.3"))
        analysis, receipt = svg_models.recognize(svg, cfg, body["topic"])
        write_json(dest / "recognition.json", dict(analysis=analysis, route=receipt))
    progress("等待动效渲染")
    with _RENDER_LOCK:
        film, evidence = run_svg_drivers(svg, dest, cfg["driver"], progress, prompt=topic,
                                       preset=cfg.get("preset"),
                                       director=svg_models if cfg["planner"] == "local" else None,
                                       analysis=analysis,
                                       **{k: cfg[k] for k in ("kind", "aspect", "duration", "background", "audio")})
    if analysis is not None:
        evidence["recognition"] = receipt
    evidence["cloud_services"] = [s["id"] for s in services(cfg)]
    evidence.update(vector=meta, topic=topic, mode="svg-motion", image_mode=cfg["engine"], settings=cfg)
    if film.suffix == ".mp4":
        evidence["mp4_sha256"] = evidence["video_sha256"]
    write_json(dest / "evidence.json", evidence)
    return film, evidence
