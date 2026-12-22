"""Photo-to-Illustration bridge using Seedream (via OpenRouter) + BiRefNet matting."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .assets import prepare_local_asset, subject_hint
from .llm import chat_json, sha256_bytes

ILLUSTRATE_PROMPT_SYSTEM = """你是顶尖的 2D 扁平矢量动画角色美术指导与骨骼绑定师。
用户上传了一张真人或主体参考图，希望先通过参考图生图模型（Seedream）将其转绘为**与 2D SVG 矢量动画场景 100% 画风统一的精致 2D 扁平卡通插画主角**（类似高端科普/国风 2D 动画讲解员）。

请根据用户的视频主题，输出单个 JSON 对象：
{
  "style_label": "4–10字画风简称（如：国风扁平矢量讲解员 / 清新扁平科普讲解员）",
  "seedream_prompt": "一段高质量中文生图提示词（120–200字），必须同时满足以下 6 条硬要求：1) **画风强约束（严禁写实照片脸）**：采用精致的 **2D 扁平矢量插画 / 卡通动画角色风格**（若主题明确要求 Q 版 / 萌系，采用 **2.5–3 头身可爱 Q 版大头比例**；否则采用 3.5–4 头身亲切萌系比例），保留参考图人物的发型、眉眼气质与神态特征，但必须完全转化为干净的扁平色块平涂、柔和均匀的深褐色细描边、温润不过曝的柔和肤色（严禁写实人像光影、严禁惨白棚拍高光）；2) **服装与鞋履**：穿着与视频主题高度契合、配色雅致柔和的利落服饰（如讲解古诗穿低饱和度青白/淡墨绿窄袖交领汉服配收腰长裙，并**必须穿着配套的国风绣花布鞋**；现代科普/西装讲师穿简约合身西装或休闲装与皮鞋/运动鞋），**严禁光脚**，严禁宽大拖沓的大水袖；3) **全身自然放松站姿**：从头顶到鞋底完整出镜，正面朝向镜头、面带温和的自然闭合微笑、双臂自然放松微垂于身体两侧（外展仅约 12°–18°、与躯干留出轻微缝隙即可，严禁僵硬大字形张开双臂或 90° T 字形、严禁抱臂插兜）、双脚穿鞋自然微开站立；4) **纯白背景**：纯白色单一干净背景（#FFFFFF），画面中只有这一个人物，四周留出适当白边；5) **绝对干净**：无文字、无水印、无边框、无手持道具、无地面阴影、无漂浮饰物。"
}"""

ILLUSTRATE_NATURAL_POSE_SYSTEM = """你是顶尖的 2D 扁平矢量动画角色美术指导。
用户上传了一张真人或主体参考图，希望先通过参考图生图模型（Seedream）将其转绘为**与 2D SVG 矢量动画场景 100% 画风统一的精致 2D 扁平卡通插画主角**（随后将整体转为纯矢量 SVG 角色出镜讲解，不需要僵硬的绑定 A-pose）。

请根据用户的视频主题，输出单个 JSON 对象：
{
  "style_label": "4–10字画风简称（如：Q版国风矢量小讲师 / 清新Q版科普讲师）",
  "seedream_prompt": "一段高质量中文生图提示词（120–200字），必须同时满足以下 5 条硬要求：1) **画风强约束（严禁写实照片脸）**：采用精致的 **2D 扁平矢量插画 / 卡通动画角色风格**（若主题明确要求 Q 版 / 萌系，采用 **2.5–3 头身可爱 Q 版大头比例**；否则采用 3.5–4 头身亲切萌系比例），保留参考图人物的发型、眉眼气质与神态特征，完全转化为干净的扁平色块平涂、柔和均匀的深褐色细描边、温润柔和肤色；2) **服装与鞋履**：穿着与视频主题高度契合、配色雅致柔和的利落服饰（如讲解古诗穿低饱和度青白/淡墨绿汉服配收腰长裙与绣花布鞋；现代科普/西装讲师穿简约西装或休闲装与皮鞋/运动鞋），严禁光脚；3) **自然亲切的讲师站姿（严禁大字形 A-pose / T-pose！）**：从头顶到鞋底完整出镜，正面略微侧身、面带温和亲切微笑，**双手自然优雅地轻叠在腰腹前（古风可作温婉拱手/轻交叠，现代可作自然垂放或轻托微举）**，双脚自然并拢或微开站稳，整体姿态生动自然，绝不张开双臂呈人偶 A-pose；4) **纯白背景**：纯白色单一干净背景（#FFFFFF），画面中只有这一个人物，四周留出适当白边；5) **绝对干净**：无文字、无水印、无边框、无手持道具、无地面阴影、无漂浮饰物。"
}"""


def craft_illustration_prompt(topic: str, *, natural_pose: bool = False) -> tuple[dict[str, str], dict[str, Any]]:
    """Prepare the illustration prompt and metadata for a topic."""
    kind = subject_hint(topic)
    system = ILLUSTRATE_NATURAL_POSE_SYSTEM if natural_pose else ILLUSTRATE_PROMPT_SYSTEM
    if kind != "human":
        system = (
            "根据题目判断参考图的主要动作主体。输出 JSON，含 subject_kind "
            "(human/animal/object/unknown)、style_label、seedream_prompt。"
            "生成白底、完整轮廓的二维扁平插画提示词，保留主体特征，去掉原背景。"
            "动物保留原物种、四肢和自然姿态，物品保留结构，不添加人脸或讲解员。"
            "人物保留服装和五官，正面全身自然站姿。"
        )
    data, meta = chat_json(
        stage="illustrate_prompt",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"视频主题：{topic}\n请为参考图主体设计同画风白底插画提示词。"},
        ],
        max_tokens=4000,
        temperature=0.3,
    )
    prompt = str(data.get("seedream_prompt") or "").strip()
    if not prompt:
        raise ValueError("LLM failed to generate seedream_prompt.")
    if kind == "unknown" and data.get("subject_kind") in ("animal", "object", "human"):
        kind = data["subject_kind"]
    return {
        "subject_kind": kind,
        "style_label": str(data.get("style_label") or "2D 主题插画"),
        "seedream_prompt": prompt,
    }, meta


def illustrate_subject_with_seedream(
    image_path: Path,
    topic: str,
    out_dir: Path,
    *,
    name: str = "subject",
    natural_pose: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Transform a reference photo into a theme-matched 2D illustration via Seedream, then matte locally."""
    from motion.gateway import inline_image
    from motion.gateway import CreateGatewayClient

    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_info, prompt_meta = craft_illustration_prompt(topic, natural_pose=natural_pose)

    from PIL import Image, ImageOps
    with Image.open(image_path) as source:
        if source.getexif().get(274, 1) != 1:
            image_path = out_dir / f"{name}.upright.png"
            ImageOps.exif_transpose(source).save(image_path)
    ref_url = inline_image(image_path)

    raw_illustrated = out_dir / f"{name}.illustrated_raw.png"
    client = CreateGatewayClient()
    gen_res = client.generate_image(
        prompt_info["seedream_prompt"],
        model="seedream-4.5",
        aspect_ratio="3:4",
        reference_urls=[ref_url],
        dest_path=raw_illustrated,
        timeout_seconds=240,
    )

    asset = prepare_local_asset(raw_illustrated, out_dir, name=name, auto_matte=True,
                                subject_kind=prompt_info["subject_kind"])
    asset["style_label"] = prompt_info["style_label"]
    asset["illustrated_raw_path"] = str(raw_illustrated)

    gen_meta = {
        "stage": "illustrate:seedream",
        "provider": "OpenRouter",
        "requested_model": "auto(seedream)",
        "actual_model": gen_res.get("model"),
        "task_id": gen_res.get("task_id"),
        "style_label": prompt_info["style_label"],
        "prompt": prompt_info["seedream_prompt"],
        "output_sha256": sha256_bytes(raw_illustrated.read_bytes()),
    }
    return asset, [prompt_meta, gen_meta]
