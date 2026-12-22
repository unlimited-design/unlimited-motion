"""Generalized image-matched layered SVG actor generator for human & quadruped locomotion.

Uses joint-local SVG layers and the JavaScript IK solver for:
  1. Any side-profile human in an authorized input image (walk, walk->run, jump, left/right).
  2. Any side-profile quadruped animal (dog, giraffe, cat, horse, etc.) with 4-leg IK
     plus articulated neckPitch / headPitch for sniffing, ducking under branches, or reaching leaves.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .auto_stride import wants_pickup
from .llm import chat_json
from .scene_vision import encode_image_data_uri


def validate_art(part):
    import re
    import xml.etree.ElementTree as ET

    tags = {
        "g",
        "path",
        "ellipse",
        "circle",
        "rect",
        "polygon",
        "polyline",
        "line",
        "defs",
        "linearGradient",
        "radialGradient",
        "stop",
    }
    attrs = {
        "id",
        "d",
        "x",
        "y",
        "rx",
        "ry",
        "cx",
        "cy",
        "r",
        "x1",
        "x2",
        "y1",
        "y2",
        "fx",
        "fy",
        "points",
        "width",
        "height",
        "transform",
        "fill",
        "stroke",
        "opacity",
        "fill-opacity",
        "stroke-opacity",
        "stroke-width",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-dasharray",
        "fill-rule",
        "stop-color",
        "stop-opacity",
        "offset",
        "gradientUnits",
        "gradientTransform",
    }
    if (
        not isinstance(part, str)
        or not part.strip()
        or "<!" in part
        or "<?" in part
        or len(part) > 100000
    ):
        raise ValueError("Invalid SVG fragment")
    root = ET.fromstring("<g>" + part + "</g>")
    for el in root.iter():
        if (
            el.tag not in tags
            or set(el.attrib) - attrs
            or (el.text or "").strip()
            or (el.tail or "").strip()
        ):
            raise ValueError(
                f"Unsupported SVG content {el.tag} {set(el.attrib) - attrs}"
            )
        for val in el.attrib.values():
            if "url" in val.lower() and not re.fullmatch(r"url\(#[\w-]+\)", val):
                raise ValueError("Non-local SVG reference")


HUMAN_ORDER = (
    "farArm",
    "farSleeve",
    "farThigh",
    "farShoe",
    "farShin",
    "nearThigh",
    "nearShoe",
    "nearShin",
    "hairBack",
    "torso",
    "head",
    "nearArm",
    "nearSleeve",
)

# The white tiger renderer builds all four limbs from the rig at frame time.
TIGER_LAYERS = ("tail", "body", "neck", "head")

QUADRUPED_ORDER = (
    "farFrontUpper",
    "farFrontLower",
    "farHindUpper",
    "farHindLower",
    *TIGER_LAYERS,
    "nearFrontUpper",
    "nearFrontLower",
    "nearHindUpper",
    "nearHindLower",
)

_HUMAN_RIG_SYSTEM = """你是一名专业二维动画原画师和角色绑定师。
你会收到一张人物输入图和动画任务需求。请忠实还原图中人物的外貌、发型、衣着配色与风格，设计一套面向右方的完整侧身人物分层 SVG（13 个基础图层，拾取时另加握持手型），供程序化 IK 骨骼引擎驱动步行、停步、起跳和拾取。

必须严格输出单个 JSON 对象（不要 Markdown 或多余解释）：
{
  "rig": {
    "thigh": 96,
    "shin": 96,
    "upperArm": 65,
    "forearm": 65,
    "shoulder": [0, -129],
    "neck": [3, -142],
    "hairTie": [-18, -26],
    "shoeBottom": 17,
    "toeX": 39,
    "heelX": -15
  },
  "stride_per_height": 0.56,
  "layers": {
    "farArm": "...",
    "farSleeve": "...",
    "farThigh": "...",
    "farShoe": "...",
    "farShin": "...",
    "nearThigh": "...",
    "nearShoe": "...",
    "nearShin": "...",
    "hairBack": "...",
    "torso": "...",
    "head": "...",
    "nearArm": "...",
    "nearSleeve": "...",
    "nearGrip": "..."
  }
}

绘制与坐标硬约束：
1. 所有图形片段使用单引号 XML 属性，仅允许 g path ellipse circle rect polygon polyline line defs linearGradient radialGradient stop；禁用外链、text、script、image、style、filter、use、clipPath、动画标签，不要输出外层 <svg>。
2. 人物总高约 400 单位，面向右方（+x）。所有部件按各自局部坐标绘制，原点 (0,0) 为本段近端转轴，竖直向下为 +y：
   - 大腿 thigh、小腿 shin 各 88..105，之和 180..206；上臂 upperArm、前臂 forearm 各 56..74。
   - 大腿起于髋 (0,0) 至膝 (0,thigh)；小腿起于膝 (0,0) 至踝 (0,shin)；鞋起于踝 (0,0)，鞋底严格在 y=shoeBottom（14..22），后跟 heelX（-20..-10），鞋头 toeX（30..44）。
   - 躯干以髋 (0,0) 为原点，下摆约 y=12，肩点 shoulder 约 [0,-129]，颈点 neck 约 [3,-142]。
   - 上臂起于肩 (0,0) 至肘 (0,upperArm)；前臂/袖口含手起于肘 (0,0) 至手端 (0,forearm)，手掌中心严格在 (0,forearm-10)。
   - 若需拿取道具，补充 nearGrip 为 nearSleeve 的握拳版，保持袖口相同，四指内扣，手掌覆盖同一握点。不要画道具。其他动作可省略 nearGrip。
   - 头部起于颈 (0,0)，头顶约 y=-58，脸朝右，忠实还原输入图人物的发型、脸型与配色。
   - hairBack 为马尾/长发背层（以 head 局部坐标 hairTie 为原点向左下延伸）；如果输入图人物是短发，hairBack 可设为 ""（空字符串）。
3. 远侧四肢（far*）比近侧略加深色以区分前后层次，关节衔接处做圆角覆盖防露缝。
4. 总 JSON 控制在 14000 字符内，坐标尽量用整数，各层只用实色或局部透明度。"""

_QUADRUPED_RIG_SYSTEM = """你是一名专业二维动物动画原画师和四足角色绑定师。
你会收到一张动物输入图（如狗、长颈鹿、猫、马、鹿等）和动画任务需求。请忠实还原图中动物的物种比例、毛色花纹与神态，设计一套面向右方的完整侧身四足动物分层 SVG（12 层），供程序化四足 IK 骨骼引擎驱动自然行走、低头闻花/钻枝、抬头够树叶和停稳。

必须严格输出单个 JSON 对象（不要 Markdown 或多余解释）：
{
  "species": "dog | giraffe | cat | horse | quadruped",
  "rig": {
    "bodyY": -210,
    "frontHip": [68, -190],
    "hindHip": [-74, -190],
    "frontUpper": 90,
    "frontLower": 90,
    "hindUpper": 92,
    "hindLower": 92,
    "pawBottom": 12,
    "neckBase": [92, -230],
    "headOffset": [28, -88],
    "tailBase": [-98, -222]
  },
  "stride_per_height": 0.48,
  "layers": {
    "farFrontUpper": "...",
    "farFrontLower": "...",
    "farHindUpper": "...",
    "farHindLower": "...",
    "tail": "...",
    "body": "...",
    "neck": "...",
    "head": "...",
    "nearFrontUpper": "...",
    "nearFrontLower": "...",
    "nearHindUpper": "...",
    "nearHindLower": "..."
  }
}

绘制与坐标硬约束：
1. 所有图形片段使用单引号 XML 属性，仅允许 g path ellipse circle rect polygon polyline line defs linearGradient radialGradient stop；禁用外链、text、script、image、style、filter、use、clipPath、动画标签，不要输出外层 <svg>。
2. 动物整体面向右方（+x），总高度约 360..420 单位，站立时四只脚掌底面落在 y=0 附近：
   - body 以 (0,0) 为躯干中心偏移原点（渲染时放在 (0, bodyY)），bodyY 在 -290..-110 之间；
   - frontHip（前肩/前髋，x > 0）与 hindHip（后髋，x < 0）为相对地面脚底中心的绑定坐标，要求 `frontHip[1] + frontUpper + frontLower + pawBottom ≈ 0` 且 `hindHip[1] + hindUpper + hindLower + pawBottom ≈ 0`（误差 ≤ 18）；
   - 四条腿的上段（*Upper）以对应肩/髋 (0,0) 为原点向下画至膝/肘 (0, upper)；下段（*Lower，含脚掌/蹄）以膝/肘 (0,0) 为原点向下画至脚底 y = lower + pawBottom；
   - neck 以颈根 (0,0) 为原点（渲染时锚定在 neckBase），向下多延伸约 28 单位圆润融入肩胸（防止低头旋转时肩颈出现硬折角缺口），向上/向右延伸至 headOffset（长颈鹿的 headOffset[1] 应在 -190..-110 以还原修长脖颈，狗/猫在 -70..-25）；
   - head 以头颈连接点 (0,0) 为原点（渲染时锚定在 neck 旋转后的 headOffset 顶端），脸朝右，含耳朵、眼睛、鼻吻；
   - tail 以尾根 (0,0) 为原点（渲染时锚定在 tailBase），向左或向后自然延伸。
3. 远侧四肢（far*）比近侧加深色调区分层次，关节交界圆润覆盖防露缝。
4. 忠实还原原图毛色、斑纹/花纹（如长颈鹿棕黄网格斑、狗的毛色与项圈/立耳等）。
5. 总 JSON 控制在 14000 字符内，坐标尽量用整数。"""

_TIGER_RIG_SYSTEM = """根据参考图绘制面向右方的侧身白虎，忠实还原头脸、瞳色、皮毛、黑色条纹和体型。
只输出一个严格 JSON 对象，结构如下：
{
  "species": "cat",
  "rig": {
    "bodyY": -255, "frontHip": [154, -217], "hindHip": [-154, -220],
    "frontUpper": 104, "frontLower": 100, "hindUpper": 105, "hindLower": 102,
    "pawBottom": 18, "neckBase": [177, -282], "headOffset": [66, -39], "tailBase": [-200, -314]
  },
  "stride_per_height": 0.62,
  "layers": {"tail": "...", "body": "...", "neck": "...", "head": "..."}
}
四条腿和爪全部由引擎逐帧绘制。只输出上述四个 SVG 片段，不要画腿、爪、足影或预留空图层。
绑定姿态以地面中心为原点，向右为正 x，总高约 400。仍须给出肩髋锚点及前后腿骨长，
对应髋点 y + 上段长度 + 下段长度 + pawBottom 约等于 0。颈根、髋点和尾根均相对地面中心。
body 局部原点位于 (0, bodyY)，连续画完整肩胸、腹部、臀部和背部条纹，让肩髋锚点嵌入皮毛内。
neck 从 neckBase 向右上伸至 headOffset，根部圆润覆盖肩部。head 以头颈连接处为原点。tail 从尾根向左下延伸，尾尖完整。
使用单引号 XML 属性，只允许 g path ellipse circle rect polygon polyline line defs linearGradient radialGradient stop。
禁止外链、脚本、图片、文字、样式表、动画以及外层 svg。坐标优先用整数，整个 JSON 尽量在 9000 字符以内。"""


def _bounded(val: Any, low: float, high: float, name: str) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not (low <= float(val) <= high):
        raise ValueError(f"Layered rig '{name}' outside [{low}, {high}]: {val!r}")
    return float(val)


def validate_layered_human(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a layered human rig specification."""
    rig = data.get("rig")
    layers = data.get("layers")
    if not isinstance(rig, dict) or not isinstance(layers, dict):
        raise ValueError("Layered human rig missing 'rig' or 'layers'.")
    thigh = _bounded(rig.get("thigh"), 84, 108, "thigh")
    shin = _bounded(rig.get("shin"), 84, 108, "shin")
    _bounded(thigh + shin, 172, 212, "thigh+shin")
    upper_arm = _bounded(rig.get("upperArm"), 52, 78, "upperArm")
    forearm = _bounded(rig.get("forearm"), 52, 78, "forearm")
    shoe_bottom = _bounded(rig.get("shoeBottom", 17), 10, 26, "shoeBottom")
    toe_x = _bounded(rig.get("toeX", 39), 24, 52, "toeX")
    heel_x = _bounded(rig.get("heelX", -15), -28, -6, "heelX")

    def _pt(key: str, xl: float, xh: float, yl: float, yh: float) -> list[float]:
        p = rig.get(key)
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"Layered human rig missing point {key}")
        return [_bounded(p[0], xl, xh, f"{key}[0]"), _bounded(p[1], yl, yh, f"{key}[1]")]

    shoulder = _pt("shoulder", -40, 40, -175, -80)
    neck = _pt("neck", -40, 40, -185, -90)
    hair_tie = _pt("hairTie", -60, 30, -90, 30)

    clean_layers: dict[str, str] = {}
    for key in HUMAN_ORDER:
        frag = layers.get(key, "")
        if key == "hairBack" and (frag is None or not str(frag).strip()):
            clean_layers[key] = ""
            continue
        validate_art(frag)
        clean_layers[key] = str(frag)
    if layers.get("nearGrip"):
        validate_art(layers["nearGrip"])
        clean_layers["nearGrip"] = str(layers["nearGrip"])

    stride_ratio = float(data.get("stride_per_height") or 0.56)
    stride_ratio = max(0.38, min(0.75, stride_ratio))
    return {
        "kind": "layered_human",
        "stride": round(400.0 * stride_ratio, 2),
        "stride_per_height": round(stride_ratio, 4),
        "rig": {
            "thigh": thigh,
            "shin": shin,
            "upperArm": upper_arm,
            "forearm": forearm,
            "shoulder": shoulder,
            "neck": neck,
            "hairTie": hair_tie,
            "shoeBottom": shoe_bottom,
            "toeX": toe_x,
            "heelX": heel_x,
        },
        "layers": clean_layers,
    }


def animal_interaction(topic: str) -> str | None:
    """Only opt in to a specialised contact when both the actor and action are explicit."""
    topic = re.sub(r"(?:不要|不许|禁止|无需|别|不)(?:再)?(?:跳过|跃过|跨过|低头|穿过|钻过|甩|喷)", "", topic)
    if re.search(r"大象|小象|象鼻", topic) and "水" in topic and "鼻" in topic and re.search(r"甩|喷", topic):
        return "splash"
    if "长颈鹿" in topic and "枝" in topic and re.search(r"穿过|低头|钻过", topic):
        return "underpass"
    if "白虎" in topic and re.search(r"跳过|跃过|跨过", topic):
        return "leap"
    return None


def configure_animal(actor: dict[str, Any], interaction: str) -> str:
    """Return generation instructions in addition to activating the rendering contract."""
    if interaction == "splash":
        if "trunk" not in actor["rig"]:
            raise ValueError("象鼻缺少独立鼻根，请重新生成绑定画稿")
        return ("每帧在 locomotion 内传 splash:{start,touch,lift,release}。均为片内秒数，依次表示停步后下探、"
                "触水、抬鼻和甩水。依次至少相隔0.2、0.12、0.35秒，release 后留1.6秒。start 时 distance 已等于 total，"
                "此后机位固定。引擎绘制象鼻、水滴和水纹，禁止另画，头颈角度保持在正负10度内。"
                "水面在脚底高度，水域从前足前方延伸至画面右边，停下时面前留出1.65个身高的空间。")
    if interaction == "underpass":
        actor["requiresPass"] = True
        return ("每帧在 locomotion 内传 underpass:{entry,exit,gap}。entry/exit 是从起始脚底中心沿行进方向量到"
                "近处细枝左右边缘的世界像素距离，gap 是脚底到枝叶最低点的竖直像素距离，约0.74个身高。"
                "细枝从高处垂下，低处不要有横跨觅食区的树干。entry 前至少0.95身高，exit 后留0.4身高，"
                "引擎按几何间隙约束颈部角度，走过整根细枝再向上够叶。")
    if interaction == "leap":
        actor["whiteTigerLeap"] = True
        return ("本镜只跳一次。每帧在 locomotion 内传 leap:{takeoff,land,landingDistance,clearance}，"
                "分别是起跳秒、前爪落地秒、落地时的累计世界路程像素和跳高像素（约0.42个身高）。"
                "landingDistance 用 distanceAt(land) 计算，落地后留足继续跑的路程，through:true 表示片尾仍跑。"
                "floorY 始终用地面高度，不要另加腾空偏移。障碍物在起跳和落地中点，身后留足一个身高容纳尾巴。")
    return ""


def validate_layered_quadruped(data: dict[str, Any], *, interaction: str | None = None) -> dict[str, Any]:
    """Validate and normalize a layered quadruped rig specification."""
    rig = data.get("rig")
    layers = data.get("layers")
    if not isinstance(rig, dict) or not isinstance(layers, dict):
        raise ValueError("Layered quadruped rig missing 'rig' or 'layers'.")

    def _pt(key: str, xl: float, xh: float, yl: float, yh: float) -> list[float]:
        p = rig.get(key)
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"Layered quadruped rig missing point {key}")
        return [_bounded(p[0], xl, xh, f"{key}[0]"), _bounded(p[1], yl, yh, f"{key}[1]")]

    paw_bottom = _bounded(rig.get("pawBottom", 12), 2, 36, "pawBottom")

    def _hip(side: str, xl: float, xh: float, upper: float, lower: float) -> list[float]:
        # Keep the standing pose at 97% reach. Clamping Y alone would change the knee bend.
        ymin, ymax = -320, -40
        x, _ = _pt(f"{side}Hip", xl, xh, ymin, ymax)
        y = -round((upper + lower) * 0.97 + paw_bottom, 2)
        field = f"{side}Hip[1] derived from {side}Upper, {side}Lower and pawBottom"
        return [x, _bounded(y, ymin, ymax, field)]

    body_y = _bounded(rig.get("bodyY"), -360, -60, "bodyY")
    front_upper = _bounded(rig.get("frontUpper"), 25, 200, "frontUpper")
    front_lower = _bounded(rig.get("frontLower"), 25, 200, "frontLower")
    hind_upper = _bounded(rig.get("hindUpper"), 25, 200, "hindUpper")
    hind_lower = _bounded(rig.get("hindLower"), 25, 200, "hindLower")
    front_hip = _hip("front", 5, 240, front_upper, front_lower)
    hind_hip = _hip("hind", -240, -5, hind_upper, hind_lower)
    neck_base = _pt("neckBase", 10, 260, -360, -50)
    head_offset = _pt("headOffset", -60, 220, -280, 80)
    tail_base = _pt("tailBase", -260, -5, -360, -50)
    extra = {}
    if interaction == "splash":
        color = rig.get("trunkColor")
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError("rig.trunkColor 应为象鼻皮肤的六位十六进制色值")
        root = _pt("trunkRoot", 5, 135, -60, 100)
        if neck_base[1] + head_offset[1] + root[1] > -145:
            raise ValueError("鼻根过低，请校正头部坐标")
        extra["trunk"] = dict(root=root, color=color, radius=_bounded(rig.get("trunkRadius"), 12, 42, "trunkRadius"))
    elif interaction == "underpass":
        extra["crown"] = _bounded(rig.get("crown", 44), 16, 90, "crown")

    clean_layers: dict[str, str] = {}
    leap = interaction == "leap"
    for key in (TIGER_LAYERS if leap else QUADRUPED_ORDER):
        frag = layers.get(key, "")
        if not leap and key == "tail" and (frag is None or not str(frag).strip()):
            clean_layers[key] = ""
            continue
        validate_art(frag)
        clean_layers[key] = str(frag)

    stride_ratio = float(data.get("stride_per_height") or 0.48)
    stride_ratio = max(0.30, min(0.75, stride_ratio))
    species = str(data.get("species") or "quadruped").strip() or "quadruped"
    return {
        "kind": "layered_quadruped",
        "species": species,
        "stride": round(stride_ratio, 4),
        "stride_per_height": round(stride_ratio, 4),
        "rig": {
            "bodyY": body_y,
            "frontHip": front_hip,
            "hindHip": hind_hip,
            "frontUpper": front_upper,
            "frontLower": front_lower,
            "hindUpper": hind_upper,
            "hindLower": hind_lower,
            "pawBottom": paw_bottom,
            "neckBase": neck_base,
            "headOffset": head_offset,
            "tailBase": tail_base,
            **extra,
        },
        "layers": clean_layers,
    }


def build_layered_rig(
    image_path: Path,
    out_dir: Path,
    topic: str,
    *,
    kind: str,
    interaction: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate and validate an image-matched layered SVG actor rig for pipeline auto_stride."""
    if kind not in ("human", "animal"):
        raise ValueError(f"Unsupported layered rig kind: {kind}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "layered_rig.json"

    data_uri, w, h = encode_image_data_uri(image_path, max_dim=768, quality=86)
    system = _HUMAN_RIG_SYSTEM if kind == "human" else _QUADRUPED_RIG_SYSTEM
    if interaction == "splash":
        system += ("\n象鼻由引擎单独绘制，head 只画脸和象牙，不得包含长鼻。在 rig 中额外提供 "
                   "trunkRoot（鼻根在 head 局部的 [x,y]，嵌入脸部约15单位）、trunkColor（#RRGGBB）、"
                   "trunkRadius（鼻根半径12至42）。")
    elif interaction == "underpass":
        system += "\n在 rig 里提供 crown，表示头颈连接点至最高角尖的距离（含耳朵，16至90）。"
    elif interaction == "leap":
        system = _TIGER_RIG_SYSTEM
    user_text = (
        f"动画任务：{topic}\n"
        f"原图尺寸（缩放后）：{w}×{h}。\n"
        "请仔细观察原图主角的外貌、比例、配色与细节，输出可直接用于 IK 骨骼驱动的严格 JSON 分层画稿。"
    )
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]
    last_err: Exception | None = None
    for attempt in range(2):
        raw_obj, meta = chat_json(
            stage=f"layered_rig:{kind}" if attempt == 0 else f"layered_rig:{kind}:retry",
            messages=messages,
            max_tokens=24000,
            temperature=0.28 if attempt == 0 else 0.18,
        )
        try:
            rig = validate_layered_human(raw_obj) if kind == "human" else validate_layered_quadruped(raw_obj, interaction=interaction)
            if interaction:
                rig["interaction"] = interaction
            if interaction == "leap":
                meta["art_layers_returned"] = len(raw_obj["layers"])
            if kind == "human" and wants_pickup(topic):
                grip = rig["layers"].get("nearGrip", "").strip()
                if not grip or grip == rig["layers"]["nearSleeve"].strip():
                    raise ValueError("拾取动作需要单独的 nearGrip 图层，请保留袖口并画出手指合拢的握持手型")
            cache_path.write_text(json.dumps(rig, ensure_ascii=False, indent=2), encoding="utf-8")
            return rig, meta
        except ValueError as exc:
            last_err = exc
            (out_dir / f"error_attempt_{attempt}.txt").write_text(str(exc), encoding="utf-8")
            if attempt == 0:
                messages = [
                    *messages,
                    {"role": "assistant", "content": json.dumps(raw_obj, ensure_ascii=False)[:4000]},
                    {
                        "role": "user",
                        "content": (
                            f"上一次分层画稿 JSON 未通过校验：{exc}。\n"
                            "请修正该字段/标签并返回完整合法的单个 JSON 对象，严禁使用禁止的 SVG 标签或外链。"
                        ),
                    },
                ]
    assert last_err is not None
    raise last_err
