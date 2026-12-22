"""Visual brief extraction and auto-routing for photo multi-object & stateful storybook inputs.

When a user authorizes cloud upload (cloud_consent=True) under image_mode="auto",
non-flat photo multi-object scenes (e.g. boats at a pier, intersecting luggage carts)
and stateful/multi-character storybooks (e.g. opening an umbrella, repairing a cracked cup)
are routed away from single-foreground cutout matting to layered SVG reconstruction
grounded in a structured visual brief extracted from the actual input image.
"""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any

from PIL import Image, ImageOps

from .assets import subject_hint
from .eye_focus import wants_eye
from .llm import chat_json

_PRESERVE_PHOTO_RE = re.compile(
    r"原图像素|像素格|放大镜|瞳孔|原貌|不重绘|不要重画|保留原照|保持原照|证件照",
    re.I,
)

_PHOTO_MULTI_OBJECT_RE = re.compile(
    r"(?:台球|桌球|斯诺克|撞球|球桌).{0,64}(?:袋口|入袋|进袋|角袋|撞|滚)"
    r"|(?:红球|白球|彩球).{0,32}(?:角袋|进袋|入袋)"
    r"|(?:两艘|两辆|两车|多艘|多辆|三艘|三辆|[两二三四五六七八九多\d]+[艘辆车船])"
    r"|(?:其他.{0,8}(?:不动|不离开|保持原位|停泊))"
    r"|(?:另一[辆艘个].{0,6}(?:不动|跟上|静止))"
    r"|(?:交错|各自停稳|先.{0,14}再跟上|不相撞|相继驶出)",
    re.I,
)

_STORYBOOK_STATEFUL_RE = re.compile(
    r"(?:打开伞|撑开|撑伞|收伞|合拢.{0,4}伞)"
    r"|(?:磕裂|摔碎|碎裂|修好|修补|缝好|粘好)"
    r"|(?:倒.{0,6}茶|递给|接.{0,4}雨)"
    r"|(?:断掉.{0,8}风筝|拴在|放飞|轮流放飞)"
    r"|(?:面包店|店主|切到.{0,6}视角|回放同一|分屏|投进.{0,6}邮筒|收到回信)",
    re.I,
)

# A carried/recovered prop and characters taking separate paths must be
# independently drawable even if the source illustration contains both.
_HANDOFF = re.compile(
    r"(?:放进|放入|放到|放下|抛入|漂过|漂到|漂出).{0,56}(?:捞|取回|拿回|拾回|接住|变成|当作)"
    r"|(?:分开|分别|分头|各自|岔路).{0,36}(?:送到|送给|递给|送往|拼成|合为)"
    r"|(?:绘本|童话).{0,70}(?:调亮|点亮|交给|递给|送给|送到|归还|摘下|交换)"
    r"|(?:捞起|捡回|拾回).{0,22}(?:当|变成|做成|装上)"
)


def continuous_story(topic: str, *, layered: bool, text_only: bool) -> bool:
    """Use one scene clock when an event or an object must cross a view change."""
    if not layered and not (text_only and re.search("绘本|童话", topic)):
        return False
    return bool(_HANDOFF.search(topic) or re.search(
        r"分屏|回放|切到.{0,8}视角|另一.{0,4}视角|轮流|同一构图|两段时间|同时.{0,18}停", topic
    ))


def scene_route_mode(topic: str, image_path: Path | None = None) -> str | None:
    """Deterministic local router for non-flat image tasks under image_mode='auto'.

    Returns:
      - 'photo_multi_object' for multi-object photo scenes (boats, carts, vehicles)
        where single-subject matting would drop background or fuse objects.
      - 'storybook_layered' for stateful/multi-character illustrated stories where a
        static cutout cannot open/crack/repair props or would duplicate props.
      - None to keep existing routing (auto_stride / cutout / etc.).
    """
    if not topic or image_path is None:
        return None
    if wants_eye(topic) or _PRESERVE_PHOTO_RE.search(topic):
        return None
    if _STORYBOOK_STATEFUL_RE.search(topic) or (
        _HANDOFF.search(topic) and not re.search(r"实拍|照片|原照|真人", topic)
    ):
        return "storybook_layered"
    if subject_hint(topic) not in ("human", "animal") and _PHOTO_MULTI_OBJECT_RE.search(topic):
        return "photo_multi_object"
    return None


def encode_image_data_uri(image_path: Path, *, max_dim: int = 768, quality: int = 86) -> tuple[str, int, int]:
    """Load an EXIF-corrected image, resize to max_dim, and return (data_uri, width, height)."""
    with Image.open(image_path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", img.width, img.height


_PHOTO_MULTI_SYSTEM = """你是精确的 2D 场景视觉分析与分层构图专家。
你会收到一张实景/照片多物体输入图以及动画任务需求。你的任务是忠实记录原图的构图、光照配色和每个独立物体的精确位置（0..1000 归一化坐标），供后续纯矢量分层重绘引擎逐件还原并驱动运动，同时确保静止物体保持原位。

必须严格输出单个 JSON 对象：
{
  "scene_summary": "1-2 句概括原图机位视角、构图布局、景深和光影氛围",
  "palette": {
    "sky_or_bg": "#十六进制",
    "ground_or_water": "#十六进制",
    "accent": "#十六进制",
    "lighting": "简要说明光线方向、色温和明暗氛围"
  },
  "background_layers": [
    "按远到近列出需在共享舞台绘制的固定背景/环境层（如远山、湖面反光、木码头栈桥、大厅地面与柱子等），不含需要运动的独立物体"
  ],
  "objects": [
    {
      "id": "简短英文键名（如 boat_lower / boat_upper / cart_cargo / cart_empty / cart_back）",
      "label": "中文名称",
      "role": "move | fixed | turn | present",
      "box": [x0, y0, x1, y1],
      "colors": ["#主色1", "#主色2"],
      "appearance": "外形、朝向、透视角度与关键细节（如船头朝向、所载红/蓝箱子等）",
      "initial_state": "首帧位置与初始状态"
    }
  ]
}

铁律：
1. box 坐标按原图归一化到 0..1000 整数（左上角 [0,0]，右下角 [1000,1000]），必须忠实反映原图中物体的实际方位与大小比例。
2. 凡是题目要求“驶出/移动/转弯/滚动/交错”的物体 role 填 move；明确要求“不动/不离开停泊位置/保持原位”的同类物体必须单独列项且 role 填 fixed。
3. objects 数量控制在 2..12 个，id 仅含英文字母、数字或下划线且以字母开头。若要求入袋，逐一标明球的位置、颜色和半径，目标袋口单列 fixed 并记录开口方位，背景禁止包含球的副本。
4. 只输出严格 JSON，不要额外解释。"""

_STORYBOOK_SYSTEM = """你是顶尖的 2D 治愈绘本美术指导与道具连续性监督。
你会收到一张绘本输入图和故事任务需求。你的任务是精准提取原图的画风、主色调光影、角色造型特征以及关键道具的初始状态，供后续多镜头分层 SVG 动画引擎保持角色与场景 100% 统一，并彻底杜绝“静态贴图无法变形”和“同一道具重复出现”的穿帮。

必须严格输出单个 JSON 对象：
{
  "scene_summary": "1-2 句概括原图画风（笔触/质感/配色氛围）、构图和光照",
  "palette": {
    "bg": "#贴合原图氛围的主底色十六进制",
    "surface": "#辅助景物或地面色",
    "primary": "#主角或主视觉主色",
    "secondary": "#核心道具或次要角色主色",
    "accent": "#点缀高光色（如金线/雨滴/星标）",
    "lighting": "原图的光影氛围描述（如暖秋微雨、雪夜路灯暖黄等）"
  },
  "characters": [
    {
      "id": "简短英文键名（如 hedgehog / robot / baker / owl / mouse）",
      "label": "中文名称",
      "appearance": "极具体的造型特征（物种/体型、毛色/材质、穿戴如红围巾、五官表情、比例）",
      "initial_pose": "原图中的站姿/朝向/动作状态"
    }
  ],
  "prop_conservation": [
    {
      "id": "简短英文键名（如 yellow_umbrella / star_cup / blue_kite）",
      "label": "中文名称",
      "appearance": "外观特征与颜色（如黄色伞面、画红星的白色茶杯）",
      "states": ["按时间顺序列出全片状态变化，如 合拢 -> 慢慢撑开 或 完好 -> 磕裂 -> 金线修补 -> 倒茶"],
      "rule": "全片同一时刻画面中只能出现这唯一一个道具，严禁同时在角色手里和桌面/背景重复绘制"
    }
  ],
  "background_layers": [
    "按远到近描述原图及后续分镜应延续的场景元素与配色风格"
  ]
}

铁律：
1. 必须忠实提取原图的配色、角色外形和道具初始状态（例如伞在原图是合着的还是开着的、风筝是断的还是完整的）。
2. 所有在剧情中会发生形态变化或易手传递的道具，必须列入 prop_conservation 并明确单物守恒规则。
3. 只输出严格 JSON，不要额外解释。"""


def _clamp_box(box: Any) -> list[int]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return [100, 100, 900, 900]
    vals = []
    for v in box:
        try:
            vals.append(max(0, min(1000, int(round(float(v))))))
        except (TypeError, ValueError):
            vals.append(500)
    x0, y0, x1, y1 = vals
    if x1 <= x0:
        x1 = min(1000, x0 + 40)
    if y1 <= y0:
        y1 = min(1000, y0 + 40)
    return [x0, y0, x1, y1]


def extract_visual_brief(
    image_path: Path,
    topic: str,
    mode: str,
    *,
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call GPT-6.3 with the authorized input image to extract a structured visual brief."""
    if mode not in ("photo_multi_object", "storybook_layered"):
        raise ValueError(f"Unsupported visual brief mode: {mode}")
    data_uri, w, h = encode_image_data_uri(image_path)
    system = _PHOTO_MULTI_SYSTEM if mode == "photo_multi_object" else _STORYBOOK_SYSTEM
    user_text = (
        f"动画任务：{topic}\n"
        f"原图尺寸（缩放后）：{w}×{h}（宽高比 {round(w / max(h, 1), 4)}）。\n"
        "请仔细观察原图并输出严格 JSON 视觉摘要。"
    )
    brief, meta = chat_json(
        stage=f"vision_brief:{mode}",
        messages=[
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ],
        max_tokens=8000,
        temperature=0.2,
    )
    if not isinstance(brief, dict):
        raise ValueError("Visual brief response must be a JSON object.")

    brief["mode"] = mode
    brief["aspect"] = round(w / max(h, 1), 4)
    if mode == "photo_multi_object":
        raw_objs = brief.get("objects")
        if not isinstance(raw_objs, list) or len(raw_objs) < 2:
            raise ValueError("photo_multi_object visual brief missing at least 2 objects.")
        cleaned = []
        seen_ids: set[str] = set()
        for idx, obj in enumerate(raw_objs[:12], 1):
            if not isinstance(obj, dict):
                continue
            oid = re.sub(r"[^a-zA-Z0-9_-]", "_", str(obj.get("id") or f"obj_{idx}")).strip("_")
            if not oid or not oid[0].isalpha():
                oid = f"obj_{idx}"
            while oid in seen_ids:
                oid = f"{oid}_{idx}"
            seen_ids.add(oid)
            role = obj.get("role") if obj.get("role") in ("move", "fixed", "turn", "present") else "present"
            cleaned.append(
                {
                    "id": oid,
                    "label": str(obj.get("label") or oid),
                    "role": role,
                    "box": _clamp_box(obj.get("box")),
                    "colors": [str(c) for c in (obj.get("colors") or [])[:4]],
                    "appearance": str(obj.get("appearance") or ""),
                    "initial_state": str(obj.get("initial_state") or ""),
                }
            )
        if len(cleaned) < 2:
            raise ValueError("photo_multi_object visual brief has fewer than 2 valid objects.")
        brief["objects"] = cleaned
    else:
        if not isinstance(brief.get("characters"), list):
            brief["characters"] = []
        if not isinstance(brief.get("prop_conservation"), list):
            brief["prop_conservation"] = []

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "visual_brief.json").write_text(
            json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return brief, meta
