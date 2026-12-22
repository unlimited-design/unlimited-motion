"""Stage 1: Open-ended storyboard, theme & cross-shot shared rig planner using openai/gpt-6.3-astra."""
from __future__ import annotations

import json
from typing import Any

from .llm import chat_json
from .diagram import interaction_checks, validate_tracks
from .scene_vision import continuous_story

PLANNER_SYSTEM = """你是顶尖的 2D 动态科普、治愈绘本与矢量动效总导演。
你的任务是将用户的主题拆解为紧凑、视觉表现力极强的分镜（科普/绘本通常 3–4 镜，带图单动作短片通常 1–2 镜），供后续的 SVG 代码动画引擎逐镜渲染。

必须严格输出单个 JSON 对象，结构如下：
{
  "title": "全片简短中文主标题（不超过14字）",
  "genre": "science | storybook | motion_graphic",
  "theme": {
    "bg": "#0b1220（全片统一底色：科普用深蓝科技风，治愈绘本用温暖柔色如 #f6efe2 或 #172536，短动效用协调柔和底色）",
    "surface": "#162238",
    "primary": "#38bdf8",
    "secondary": "#f59e0b",
    "accent": "#34d399",
    "text": "#f8fafc（必须与 bg 形成高对比度）",
    "muted": "#94a3b8",
    "font": "'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"
  },
  "visual_bible": "2–3 句话统一全片的美术规范（描边粗细、光影风格、主要角色/装置的外形与固定方位，确保跨镜视觉连贯）",
  "shared_rig": {
    "needed": true,
    "description": "当多镜共用同一固定装置或固定背景舞台时设为 true，并精确写死跨镜绝不可改变的公共元素、外形与大致坐标（例如：外电路中央固定为同一个带螺口小灯泡，严禁在任何镜换成电阻或指针表；或海滩左侧固定一块灰褐色圆润大礁石与浅水岸线作为全程参照）。单镜短片设为 false。"
  },
  "shots": [
    {
      "id": "shot_01",
      "title": "本镜小标题（4–10字）",
      "narration": "本镜配音旁白（中文，口语自然温柔或清晰准确，16–40字，不要写括号舞台说明）",
      "anchor_words": ["必须严格取自本镜 narration 原文的 2–4 个关键触发词"],
      "visual_brief": "详细的本镜动态画面与构图说明：明确主体位置、动作过程与因果先后顺序（分别对应哪些 anchor_words）、以及避免文字拥挤的布局安排。",
      "use_input_image": false
    }
  ]
}

铁律：
1. 每镜 narration 必须是自然连贯的中文口播，绝不含 Markdown 或舞台提示词。
2. anchor_words 中的每个词必须逐字出现在本镜 narration 中，按时间先后排列，用于精确驱动动画节奏。
3. 因果顺序与物理逻辑必须严谨；绘本故事要注重情绪递进、留白与温柔节奏，不要塞满多余文字标签。
4. 底部 y=590..720 留给外层统一 HTML 字幕条，顶部 y=0..68 留给外层统一眉题栏；visual_brief 只安排中间核心舞台（y=75..580）。
5. 若指定了插画分层规则，优先执行该规则。否则，如果用户提供了本地主体图片（资产名 subject），请将其作为核心视觉主体，在相关镜头将 use_input_image 设为 true，并说明如何让原图主体配合动态背景/障碍物/光影自然运动（例如平移、跳跃抛物线、倾斜、缩放、投影、视差前景等），保留原图真实质感。"""


def plan_storyboard(
    topic: str,
    *,
    has_image: bool = False,
    image_mode: str = "cutout",
    image_meta: dict[str, Any] | None = None,
    shot_count: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ask GPT-6.3 to plan a coherent multi-shot storyboard + visual bible + shared rig."""
    user_lines = [f"主题：{topic}"]
    if shot_count is not None:
        user_lines.append(f"请规划恰好 {shot_count} 个分镜。")
    kind = (image_meta or {}).get("subject_kind")
    layered = has_image and image_mode == "illustrate" and kind in ("object", "animal")
    diagram = has_image and image_mode in ("diagram", "photo_multi_object")
    storybook = has_image and image_mode == "storybook_layered"
    continuous = shot_count in (None, 1) and continuous_story(
        topic, layered=storybook, text_only=not has_image
    )
    if has_image and image_mode == "photo_multi_object":
        obj_tracks_hint = {o["id"]: o["role"] for o in (image_meta or {}).get("objects", []) if isinstance(o, dict) and o.get("id")}
        user_lines.append(
            f"插画分层规则（实景多物体分层重绘）：已看图提取原照片的场景构图、光照配色与各独立物体位置（box 为左上右下各自归一到 0..1000）：{json.dumps(image_meta, ensure_ascii=False)}。"
            "严禁整图贴静态抠图（所有镜头 use_input_image=false）。请忠实还原原图的视角、配色、固定背景层（如湖面/码头/远山或大厅/地面）以及每个独立物体的方位与外形。"
            "在 visual_brief 中逐一写清谁先动、谁后跟上、谁保持原位不动、交错时的前后遮挡顺序（z-order）与停稳位置；连续动作优先 1–2 镜讲清，避免频繁切镜。"
            f"【必填字段】shots 数组里的每一个镜头对象都必须直接包含 tracks 和 contacts 两个字段，例如：\"tracks\": {json.dumps(obj_tracks_hint, ensure_ascii=False)}, \"contacts\": [] 。"
            "tracks 的键必须是简短英文名，值只能是 move / turn / fixed / present 之一；凡题目要求不动/不离开停泊位置的物体标为 fixed，移动物体标为 move；contacts 只列明确发生实体接触的物体键对，无接触填 []。"
        )
    elif storybook:
        user_lines.append(
            f"插画分层规则（绘本状态分层重绘）：已看图提取原绘本的画风、光影色调、角色外形与核心道具单物守恒清单：{json.dumps(image_meta, ensure_ascii=False)}。"
            "因剧情包含道具形态变化（如合拢到撑开伞、茶杯磕裂再金线修补倒茶、断风筝修好放飞）或多角色交互，**严禁贴静态原图 cutout**（所有镜头 use_input_image=false）。"
            "多镜启用 shared_rig.needed=true，单镜把共享设计写入 visual_bible。严格锁死：1）与原图画风及 palette 完全一致的底色和光影氛围；"
            "2）通过 renderHero(x, y, pose) 忠实还原原图主角的外形、配饰与多姿态动作；"
            "3）prop_conservation 中列出的每个唯一道具必须有独立可控的状态参数（如 umbrellaOpen: 0..1、cupState: 'intact'|'cracked'|'gold'|'pouring'），"
            "全片同一时刻画面中绝不允许出现两份相同道具（严禁角色手里拿一个、桌面/背景又画一个）。"
        )
    elif diagram:
        user_lines.append(
            f"插画分层规则：这是多物体示意图。已在本地测得整幅图的主要色块 {image_meta}。"
            "box 为左上右下各自归一到 0..1000。色块含描边和局部细节，不代表物体数量。"
            "依据原题建立一套 SVG 场景，保持原图方位、数量与颜色。没有可贴入的主体图片。"
            "逐一说明谁动谁停、谁先接触谁、位置如何衔接、最后停在哪里。连续动作优先一镜到底。"
            "每镜增加 tracks 对象，用英文短名作键，值为 move（屏幕上显著位移）、turn（明显旋转）、"
            "fixed（全镜在屏幕坐标静止）或 present（只要求曾出现）。标记关键物体本身，"
            "不包括背景和特效。跟拍时不得给随镜头移动的物体填 fixed。"
            "另填 contacts 数组，只为本镜明确发生实体接触的两物体列出一对键，例如 [[\"a\",\"b\"]]，没有就填 []。"
        )
    elif layered:
        user_lines.append(
            f"插画分层规则：主体类型 {kind}，当前透明插画的描述与调色板 {image_meta}。"
            "每镜在 visual_brief 列明每个物体的数量、固定或运动状态、关键接触点和遮挡次序。"
            "每镜另填 image_role。单个可直接使用的完整主体用 actor，use_input_image=true；"
            "多物体独立运动、实验装置或已由共享绘制的角色用 reference，use_input_image=false，"
            "根据题目与配色在主场景分层绘制一次，禁止额外缩略图、角落参照和重复道具。"
            "用户明确要求原照片首帧或原图布局时保留原图要求，禁止用另一套场景替代。"
            "动物行走需分别规划四肢支撑和摆动，取放道具时同一时刻只能有一个持有者。"
        )
    elif has_image and image_mode == "illustrate":
        style_lbl = (image_meta or {}).get("style_label") or "同画风 2D 插画"
        user_lines.append(
            f"用户上传了真人参考照，已通过 Seedream 预先转绘为【{style_lbl}】透明插画角色（资产名 subject，宽×高={(image_meta or {}).get('width')}×{(image_meta or {}).get('height')}）。"
            "请务必在相关镜头将 `use_input_image` 设为 `true`，让该插画人物作为**100% 不透明的最前景清晰主角**（严禁把半透明云雾、渐隐蒙版盖在人物脸上），并与全片同画风场景、诗句或图解自然互动。"
        )
    elif has_image and image_mode == "unlimited_svg":
        fills = ", ".join((image_meta or {}).get("fills") or [])
        user_lines.append(
            f"用户提供了一张主体图片，且已由 Unlimited-SVG 精准转换为纯矢量 SVG 资产 `subject_svg`（viewBox={(image_meta or {}).get('viewBox')}，路径数={(image_meta or {}).get('path_count')}，主色：{fills}）。"
            "请务必以该纯矢量 `subject_svg` 作为核心主角（`use_input_image` 设为 `true`），规划高完成度的动态表演、光影扫光、物理弹性与周边互动元素，"
            "充分展示“高保真纯矢量主体 + 精美程序化动效”的融合效果。"
        )
    elif has_image and image_mode == "stylized_rig":
        pal = ", ".join((image_meta or {}).get("palette") or [])
        user_lines.append(
            f"用户提供了一张主体参考图（本地主色：{pal or '按主题自定'}），但本片需要大幅度肢体动作（如奔跑、起跳、跨栏、低头、拾物）。"
            "因此 **严禁将静态原照当纸牌平移**（所有镜头 `use_input_image` 必须设为 `false`），请务必启用 `shared_rig.needed = true`，"
            "在 `shared_rig.description` 中明确要求用**多关节程序化矢量骨骼角色 `renderHero(x, y, pose)`**绘制该动物/角色（还原其物种特征、条纹/花纹与主色），"
            "并细致规划奔跑步态周期、起跳蓄力、腾空四爪过障、前后爪依次落地与尾巴摆动。"
        )
    elif has_image:
        desc = "用户提供了一张本地主体图片（资产名 subject"
        if image_meta:
            desc += f"，透明去背={image_meta.get('matted_transparent')}，宽×高={image_meta.get('width')}×{image_meta.get('height')}"
        desc += "）。请务必保留原图主体（use_input_image 设为 true），将其作为真实前景透明图层嵌入 SVG 动画中，在周边绘制与之匹配的精美视差背景、地面投影、障碍物或互动道具。"
        if image_meta and image_meta.get("auto_stride"):
            desc += "本片已绑定连续步态骨骼（auto_stride），连续行走/加速/低头穿枝等单一连贯动作请优先规划为 1 个完整镜头（一镜到底），避免中途切镜导致环境跳变或步态中断。"
        user_lines.append(desc)

    interactions = interaction_checks(topic) if diagram and shot_count in (None, 1) else []
    if interactions:
        user_lines.append("连续接触过程只用一个镜头，保留从靠近、接触、受力、分离到最终停稳的全部阶段。")
    if (image_meta or {}).get("standing_wave"):
        user_lines.append("本题采用固定原图的手臂关节绑定。只用一个固定全身镜头，use_input_image=true，"
                          "按原题描述准备、抬手、挥动、放回、静止。仅需安排周围环境，人物动作由引擎执行。")
    if continuous:
        user_lines.append(
            "连续事件采用单一时间轴。只输出一个 shot_01，全部剧情、换景、切换视角、时间跳转均在此镜内编排。"
            "按原题顺序规划完整动作，旁白约55–85字，选4–7个不同的关键动作原词作锚点。"
            "visual_brief 中逐段说明时间、构图、谁拿着什么、接触与离开、切换前后保持的特征和位置。"
            "若题目要求分屏，两侧共享同一事件时刻，完成反应后再合屏。若要求回放，用两个视角重复同一事件。"
            "保留最后的动作和停留时间。不要为换景另建 shot，不要增添道具副本或无关情节。"
        )
    eye = (image_meta or {}).get("eye_focus")
    if eye:
        user_lines.append(
            f"已实测主体的{eye['side']}眼。眼部特写必须独立成镜，新增字段 eye_view=zoom，"
            "从整张图平滑推到该眼并停留。若要求像素格，紧接独立一镜 eye_view=pixels，"
            "从该眼推至高光并拼出真实像素。两镜由 ctx.renderEyeLens 自动完成，"
            "其余镜头省略此字段，不要自行裁切。旁白称这只眼睛，不猜左右。")
    messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user", "content": "\n".join(user_lines)},
    ]
    plan, meta = chat_json(
        stage="planner",
        messages=messages,
        max_tokens=16000,
        temperature=0.3,
    )
    try:
        validate_storyboard(plan)
        if diagram:
            for shot in plan["shots"]:
                validate_tracks(shot)
    except ValueError as first_err:
        if not diagram:
            raise
        # One targeted structural retry when diagram/photo_multi_object omits tracks/contacts.
        retry_messages = [
            *messages,
            {"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)},
            {
                "role": "user",
                "content": (
                    f"上一次分镜 JSON 未通过校验：{first_err}。\n"
                    "请修正并返回完整的单个 JSON 对象，确保 shots 中每个镜头对象都包含合法的 "
                    "tracks（值为 move/fixed/turn/present）和 contacts（字符串二元组数组或 []）。"
                ),
            },
        ]
        plan, meta = chat_json(
            stage="planner:retry",
            messages=retry_messages,
            max_tokens=16000,
            temperature=0.2,
        )
        validate_storyboard(plan)
        for shot in plan["shots"]:
            validate_tracks(shot)
    plan.pop("diagram", None)  # Only a locally measured layout may activate track checks.
    plan.pop("visual_brief", None)
    plan.pop("continuity_request", None)
    plan.pop("standing_wave", None)
    if diagram:
        plan["diagram"] = {
            "request": topic,
            "layout": image_meta,
            **({"source_mode": image_mode} if image_mode != "diagram" else {}),
            **({"interactions": interactions} if interactions and len(plan["shots"]) == 1 else {}),
        }
        for shot in plan["shots"]:
            shot["use_input_image"] = False
    if storybook:
        plan["visual_brief"] = image_meta
        plan["shared_rig"]["needed"] = len(plan["shots"]) > 1
        for shot in plan["shots"]:
            shot["use_input_image"] = False
    if continuous:
        plan["continuity_request"] = topic
        # Keep the planner's words, beats and camera directions together even
        # if it split a replay into separate shots. They share one renderShot.
        beats = plan["shots"]
        if len(beats) > 1:
            plan["shots"] = [dict(
                id="shot_01", title=plan["title"], use_input_image=False,
                narration="".join(s["narration"] for s in beats),
                anchor_words=list(dict.fromkeys(w for s in beats for w in s["anchor_words"])),
                visual_brief="\n".join(f"{s.get('title', s['id'])}：{s['visual_brief']}" for s in beats),
            )]
        plan["shared_rig"]["needed"] = False
    if eye:
        views = [s.get("eye_view") for s in plan["shots"]]
        if "zoom" not in views or ("像素格" in topic and "pixels" not in views):
            raise ValueError("分镜缺少实测眼部特写或像素镜头")
        for shot in plan["shots"]:
            if shot.get("eye_view") in ("zoom", "pixels"):
                shot["use_input_image"] = True
    if layered:
        for shot in plan["shots"]:
            role = shot.get("image_role")
            if role in ("actor", "reference"):
                shot["use_input_image"] = role == "actor"
                if role == "reference":
                    shot["visual_brief"] += (
                        f" 参考配色 {(image_meta or {}).get('palette', [])}。仅绘制一套场景，"
                        "每个动作对象使用独立图层，禁止叠加静态参考副本。"
                    )
    return plan, meta


def validate_storyboard(plan: dict[str, Any]) -> None:
    if not isinstance(plan.get("title"), str) or not plan["title"].strip():
        raise ValueError("Storyboard missing valid 'title'.")
    theme = plan.get("theme")
    if not isinstance(theme, dict) or not theme.get("bg") or not theme.get("text"):
        raise ValueError("Storyboard missing valid 'theme'.")
    shots = plan.get("shots")
    if not isinstance(shots, list) or not (1 <= len(shots) <= 8):
        raise ValueError("Storyboard must contain 1 to 8 shots.")
    if "shared_rig" not in plan or not isinstance(plan["shared_rig"], dict):
        plan["shared_rig"] = {"needed": False, "description": ""}
    if len(shots) <= 1:
        plan["shared_rig"]["needed"] = False
    for idx, shot in enumerate(shots, start=1):
        if not isinstance(shot, dict):
            raise ValueError(f"Shot #{idx} must be an object.")
        if not shot.get("id"):
            shot["id"] = f"shot_{idx:02d}"
        narration = str(shot.get("narration") or "").strip()
        if len(narration) < 4:
            raise ValueError(f"Shot {shot['id']} narration is too short.")
        if not str(shot.get("visual_brief") or "").strip():
            raise ValueError(f"Shot {shot['id']} missing visual_brief.")
        anchors = shot.get("anchor_words")
        if not isinstance(anchors, list) or not anchors:
            raise ValueError(f"Shot {shot['id']} missing anchor_words.")
