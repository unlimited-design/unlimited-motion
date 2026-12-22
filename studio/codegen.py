"""Stage 2.5 & 3: Cross-shot shared base rig + per-shot open SVG codegen & self-healing repair."""
from __future__ import annotations

import json
from typing import Any

from .llm import chat_code

SHARED_BASE_SYSTEM = """你是顶尖的 2D 矢量场景与角色架构师。
请为一个多镜头 1280×720 SVG 动画编写**跨镜共享基座与统一主角模块**（纯 JavaScript，无外部依赖、无 DOM 访问、无 Math.random）。

### 必须遵守的契约
定义以下三个顶层导出（普通全局 const 与 function）：
```js
const SHARED_COORDS = {
  // 供各分镜对齐的关键固定坐标，例如 rockX, rockY, rockRadius, shellX, shoreX, groundY, bulbX, bulbY 等
};

function renderSharedBase(ctx, opts = {}) {
  // 返回对象 { defs: "...", backdrop: "...", foreground: "..." }
  // defs: 公共 <linearGradient>/<radialGradient>/<filter> 字符串（不含外层 <defs> 标签，id 全部以 sb_ 开头）
  // backdrop: 位于主角后方的固定背景/舞台（天空、沙滩、海浪、烧杯/装置底图等，不含外层 <svg>）
  // foreground: 位于主角前方的可遮挡前景物体（例如绘本里可供主角躲藏的大礁石本体与前景草丛；无前景遮挡需求时返回 ""）
  // opts 可支持简单动态参数如 { waveShift: 0, wetSand: 0, bulbGlow: 0 }，所有参数必须有默认值
  return { defs: "...", backdrop: "...", foreground: "" };
}

function renderHero(x, y, pose = {}) {
  // 绘本/角色/动物故事必选：绘制全片 100% 造型统一的唯一主角（以 (x, y) 为锚点中心或脚底中心，在注释说明）
  // 支持通过 pose 控制丰富动作与多关节姿态（所有字段必须带安全默认值）：
  // - 绘本小角色例：{ scale: 1, facing: 1, eyeState: "open"|"wide"|"closed"|"shy", clawState: "open"|"hug", crouch: 0, reachFoot: 0 }
  // - 四足动物/奔跑越障例：{ scale: 1, facing: 1, runPhase: 0, jumpPhase: 0, bodyPitch: 0, tailWave: 0, frontLegDeg: 0, hindLegDeg: 0 }
  //   要求四足动物必须分远侧前后腿（略深色）与近侧前后腿（主色），每条腿分上肢+下肢两段关节旋转，奔跑时四腿交替迈步，腾空时前肢前伸后肢蹬直，落地前爪先触地后爪再着地，尾巴自然摆动且不出框！
  // 若本片是纯科学装置无角色，返回 "" 即可。
  return "";
}
```
硬性要求：
1. `renderSharedBase(ctx)` 和 `renderHero(640, 360)` 在不传可选参数时必须安全返回有效字符串，绝不含 `NaN` 或 `undefined`。
2. 绘本故事中，如果要让主角能“躲在礁石/障碍物后面”，**必须把礁石放在 `foreground` 层**（而不是画死在 `backdrop` 里），这样分镜把主角画在 `backdrop` 和 `foreground` 之间时就能自然被礁石遮挡，绝不穿帮！
3. `backdrop`/`foreground` 中**不要画任何底部字幕**，所有主体位于安全区 `y ∈ [74, 584]` 内；**严禁用安全区矩形 `<clipPath>`（如 `x="45" y="78" width="1190" height="500"`）裁切海浪、背景、光晕或角色**，背景/海浪/光晕须铺满画布或自然羽化，绝不出现直边硬切。
4. **跨镜道具与地平线连续性**：同机位下已存在的固定场景道具（如木桌、秒表、礁石）须保持常驻，不要加随意隐藏固定道具的开关；在 `SHARED_COORDS` 中固化地面线与配角落点，防止配角悬空；夜景/暗化遮罩须位于前景树干之后或统一覆盖全画幅，禁止半截横切树干造成水平色差带。
5. **代码必须简洁精炼（控制在 190 行以内）**：重复元素请用简短的 `for` 循环或小工具函数生成。
6. 只输出纯 JavaScript 代码，不要多余解释文字。"""

CODEGEN_SYSTEM = """你是顶尖的 2D 矢量动态图形、治愈绘本与科普动画工程师，精通纯 JavaScript 程序化生成 1280×720 SVG 动画。
请为当前单个分镜编写**纯 JavaScript 源码**，只输出代码（不要解释文字）。

### 必须遵守的函数契约
定义一个顶层函数：
```js
function renderShot(t, ctx) {
  // t: 当前镜内秒数 (0 <= t <= ctx.duration)
  // ctx: { duration, width: 1280, height: 720, safeArea, theme, anchors, words, speechActivity, assets, sharedBase, sharedCoords }
  // 返回完整的 <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720">...</svg> 字符串
}
```

### 硬性工程约束（触发自动门禁）
1. **纯离线无副作用**：禁止访问 `window`、`document`、`fetch`、`require`、`import` 或外部图片/字体 URL；所有动画严格由 `t` 确定性计算，严禁 `Math.random()`。
2. **复用跨镜共享基座与统一主角（若有）**：
   - 如果 `ctx.sharedBase` 可用，**必须调用 `const base = ctx.sharedBase(opts)`**：
     - 把 `${base.defs}` 放进 `<defs>`；
     - 按正确空间层序拼装：`${base.backdrop}` → **躲在前景遮挡物后面的角色/元素** → `${base.foreground || ''}` → **走到前景开阔处的角色/特效**！
     - 严禁让角色悬浮或贴附在前景遮挡物（如大礁石）正面立面上造成空间穿帮；躲藏/退缩时必须把角色渲染在 `${base.foreground}` 之前！
   - 如果 `ctx.renderHero` 可用且返回非空图形，**绘本主角必须通过 `ctx.renderHero(x, y, pose)` 绘制，严禁各镜自己另画一套不同造型的主角**！
   - 严禁擅自改动共享装置的关键部件（例如把共享小灯泡换成电阻或电流表）。
   - 每一个字幕动作描述（如“又藏了藏”“悄悄伸出一只脚”“往前走几步停在浅水边”）都必须在画面位移与 `pose` 参数上清晰可见，不可原地静止；台词明确写出先后顺序（如“先探出眼睛，再伸出钳子”）时，必须严格按对应关键词锚点分步展现，禁止提前露出后续部位；同机位相邻镜头不得凭空隐藏或删掉已存在的固定道具（如木桌、秒表），配角必须稳坐于 `SHARED_COORDS` 地面线上，严禁悬空。
3. **安全区与零字幕冲突**：
   - 画布 `1280×720`，顶部 `y < 70` 留给外层眉题栏，底部 `y > 585` 留给外层统一 HTML 字幕条。
   - **严禁在 SVG 内绘制底部字幕或大段旁白文字**！
   - 所有主图形与标注文字必须通过坐标排版自然落在 `x ∈ [45, 1235]`、`y ∈ [78, 578]` 内；**严禁用安全区矩形 `<clipPath>`（如 `45, 78, 1190, 500`）包住场景、海浪、光晕或缩放/拉远中的角色**，避免产生矩形硬切边、光晕方框或边缘残片！
4. **文字防重叠与高对比度**：
   - 科普图签简短清晰（每条 ≤ 12 字），字体 ≥ 15px，使用 `ctx.theme.font`，配色与背景高对比度。
   - 绘本故事画面以插画与角色表演为主，**尽量少放甚至不放画面内文字标签**，把叙事交给画面与底部字幕。
   - 严禁两个 `<text>` 重叠；需要切换文字时，旧文字直接用条件判断跳过渲染（不要留 `opacity: 0` 的文字）。
5. **精准音画锚点驱动**：
   - `ctx.anchors` 提供了本镜配音中每个关键词的真实时间 `{ start, end }`（单位秒）。
   - `ctx.speechActivity(t)` 返回当前时刻真实配音的开口状态 `{ speaking: boolean, openness: 0..1, word: string }`（基于逐词时间戳 `ctx.words`），可用于驱动人物嘴巴张合与说话节奏。
   - 用缓动函数（`smoothstep` / `easeOutCubic`）把关键动作精确绑定到 `ctx.anchors["关键词"].start`。
6. **保留真实输入原图或 Unlimited-SVG 矢量主体**：
   - 当 `ctx.assets.subject_svg` 存在（Unlimited-SVG 转换的纯矢量主体）时：
     - **必须优先使用 `ctx.renderSubjectSvg(cx, cy, targetSize, { groundFeet: true, skewXDeg, scaleX, scaleY, rotateDeg, opacity })` 将 Unlimited-SVG 纯矢量主角嵌入画布**，严禁自己重画一套粗糙简笔画替代它，也**严禁手写正则去拆解/重组 `raw_svg_reference` 拼 `<symbol>`**（极易丢失填充图层导致画面破损）！
     - 如需做精细局部特效（例如只对奖牌圆盘扫光、绝不溢出到上方丝带，或用主体轮廓做 `<clipPath>` 高光遮罩），可结合 `ctx.assets.subject_svg.inner` / `viewBox` 精准对齐坐标与配色。
     - **如果 `ctx.assets.subject_svg` 是站立的 Q 版/卡通人物讲解者**：
       1. **严禁对全身使用 `rotateDeg` 或外层 `rotate(...)` 摇摆**（会导致双脚一高一低翘起离地），也**严禁手写正则去解析 `raw_svg_reference` 找五官**！必须直接传 `{ groundFeet: true, rotateDeg: 0, skewXDeg, scaleY, lookX, lookY, mood, blink, openness: sp.openness }` 给 `ctx.renderSubjectSvg(...)`（底层已内置精准 `face_rig` 眼神/表情/实时口型与贴地阴影）；
       2. **按本镜语境明确切换神态与视线（须随 `ctx.anchors` 清晰可见）**：
          - 普通开场讲解：`mood: "smile"`, `lookX: 0`, `lookY: 0`, `skewXDeg` 随呼吸轻摆（`-1..+1°`）；
          - 疑惑/看地上（如「疑是地上霜」）：`mood: "curious"`, `lookX: 0.45`, `lookY: 0.7`, `skewXDeg: -2.2`, `scaleY: 0.985`；
          - 抬头/望月/看右侧图解（如「举头望明月」）：`mood: "awe"`, `lookX: 0.85`, `lookY: -0.75`, `skewXDeg: -3.2`（向右倾）, `scaleY: 1.02`；
          - 低头/思故乡/沉思（如「低头思故乡」）：`mood: "pensive"`, `lookX: 0.1`, `lookY: 0.85`, `skewXDeg: 2.0`, `scaleY: 0.965`（下垂眼睑 + 温柔思念口型，严禁僵硬咧嘴笑）；
       3. **完整入画、前景纯净与跨镜连贯**：`ctx.renderSubjectSvg(cx, cy, targetSize, ...)` 的 `(cx, cy)` 是人物**中心点**（非脚底！），站立讲解人物请设 `cx ≈ 220–260, cy ≈ 390–410, targetSize ≈ 320–350`，确保双脚完整入画且脚底与贴地阴影稳落在 `y ≈ 555–575`（绝不裁切脚部，也不与底部居中字幕条冲突）；人物必须渲染在所有背景月光、云雾、暖光晕层**之上**，且**严禁给 `renderSubjectSvg` 外层套亮色 SVG `<filter>` 轮廓光**（会把脚底暗影一并染成浅灰硬斑）；同机位固定房间道具（如木床、窗框）须在 `renderSharedBase` 中常驻；切换分镜后，画面内主诗句与对应视线（如低头思故乡从 `t = 0` 即转向下视 `lookY > 0`、`mood: "pensive"`）须立即同步切换。
   - 最高优先级：available_assets.subject.auto_stride 存在时，覆盖下列所有主体规则。每帧只调用一次 `ctx.renderAnimatedSubject(t,screenCenterX,floorY,height*ctx.assets.subject.aspect,height,{locomotion:{distance,total,direction:1,flight:0}})` 并将结果直接放入 SVG。包括停步时也必须调用。位置为脚底中心，distance 是本程累计世界像素路程，0 到 total，total 必须大于零。每个步态周期的世界距离为 height*available_assets.subject.stride_per_height，步行每秒约1至2周期，小跑每秒约2至3周期。停下冻结 distance，镜头平移不影响累计距离，向左用 direction:-1，跳跃期间 flight 从 0 到 1。若需从慢走加速到小跑，传 `walkUntil`（慢走结束时的累计像素路程，之后平滑加速成小跑）。若采用跟拍镜头，跑道标线、栅栏、树木与路牌必须随同一世界位移 `-cameraX` 同步向左平移，严禁背景静止而只让路牌单独滑行！若 `auto_stride` 为 `layered_quadruped` 且剧情需低头闻花/钻过低枝或抬头够树叶，可额外传 `neckPitch`（度，正值如 45..65 低头，负值如 -15..-25 抬头）与 `headPitch`（度），钻细枝时细枝高度必须高于低头后的头顶留出清晰空隙。禁止重复绘制主体、切图、遮盖、额外位移和阴影。
   - layered_human 跑步时将以下字段放在 locomotion 内。起跑前约 0.45 秒可将 ready 从 0 增到 1，迈步后降到 0。三步加速时 walkUntil 约为 0.1 个身高，前三次落脚的时间间隔依次缩短，路程由缓到快连续递增。片尾仍在跑的这一程全程传 through:true，需收步的一程省略。跳跃时保持 floorY 为地面，仅用 flight 驱动腾空，跨跳可用 lead:"far" 指定远腿领跳。
   - layered_human 折返时先减速到零，再留 0.8–1.0 秒原地转身。turn 从 0 线性增到 1，转身前后分别保持 0 和 1。前半程停在 distance=total，turn 到 0.5 时改用相反 direction 并切到回程 total、distance=0。转完再增加回程距离。转身时保持世界坐标和高度不变，不额外翻转画面或角色。
   - layered_human 单手拾取或提放道具时（requiresGrip=true 时必须），每帧在 locomotion 内传相同的 interaction。示例（秒和像素须按实际镜头换算）：
     interaction:{svg:propArt,bottom:85,radius:32,pick:{at:300,offset:90,start:2,touch:3,lift:3.25,end:4.4}}
     propArt 是一个局部 SVG 片段，实际把手/握点穿过 (0,0)，底边 y=bottom，半宽 radius。不含外层平移和阴影。道具只交给 interaction 绘制，禁止另画、另设手或道具轨迹。渲染器负责弯腰、触碰、握紧、提起、携带及松手。
     at 是停步时累计 distance；offset 为向前的手柄距离（取人物高度的 20% 至 26%），surface 默认为 0，可填桌面距地高度。start 至 end 必须停住，distance 严格等于 at；触碰前和提起后各留足半秒，touch 到 lift 停至少 0.15 秒。全镜头身高和朝向固定，中心 x=起点+direction*distance-cameraX。不跑跳。若还需放下，在 interaction 内增加 place:{at:600,offset:90,start:6,touch:7,release:7.25,end:8}，先着地再松手。
   - 当 `ctx.assets.subject` 存在（透明 PNG 原照或 Seedream 同画风插画）时：
     - 单镜头固定机位的黄外套、深色长裤、深色马尾人物插画左右步行时，使用侧面重绘步态骨架 `ctx.renderAnimatedSubject(t, x0, y, width, height, {walk:{toX:x1,start:0.32,stop:duration-0.8,jacket:"#ffdb73"}})`。x0、x1 为起终点左边界，保持常数，按实际镜头设置秒数，stop > start，步行每秒约半个身高。全程包括站立只调用该接口一次，自带收步和影子，禁止另叠平移或讲解手势。此画稿仅用于上述外观，不适用其他人物或照片。
     - 侧面走跑的短发或马尾夹克卡通人物，允许侧面重绘时必须使用 `ctx.renderAnimatedSubject(t,screenCenterX,floorY,width,height,{locomotion:{distance,total,direction:1,jacket:"#4986c8",shade:"#295184",shortHair:true,walkUntil:0,flight:0,turn:0}})`。按画稿取色和发型。distance 为这一程世界坐标已走像素，单调从 0 至 total，跟拍仍按世界位移。向左 direction 为 -1。walkUntil 是开始加速前步行距离，纯走填 total。flight 在一次跨跳期间从 0 到 1。折返时 turn 从 0 到 1，中点翻转方向并重置这一程距离。自带影子，全程禁叠其他主体、手势、裁切或位移。需保留原貌的照片不适用。
     - 非移动的讲解人物 **优先调用 `ctx.renderAnimatedSubject(t, x, y, width, height)`**（若可用），它会自动基于 DWPose 骨骼与真实配音驱动**抬手手势、实时唇动、自然眨眼与呼吸微动**（`x, y` 为人物左上角坐标，`width/height` 保持 `ctx.assets.subject.aspect` 比例）；
     - 若 `ctx.renderAnimatedSubject` 不可用，再使用 `<image href="${ctx.assets.subject.data_uri}" width="..." height="..." opacity="1" />`；
     - **自然落地与比例硬约束（严禁突兀贴纸感）**：
       1. 人物身高控制在画面 **48%–56%（height ≈ 345–405px）**，**直接自然站立在场景地面/岸边/前景台地上（优先放在左侧 `x ∈ [70, 260]`、脚底落在 `y ≈ 550–575` 附近，面向右侧诗句与主视觉区）**；
       2. **严禁用圆形画框、木窗框、相框强行套住全身人物**（避免手脚穿出框外显得像僵硬贴图）；
       3. **防灵异硬约束**：人物图层必须放在所有背景山水、云雾、光晕、水波之上（最前景主体层），且人物自身 `opacity` 恒为 `1`，严禁把半透明云雾叠在人物脸部与身上！
7. **无 NaN / undefined**：所有数值做好 `clamp` 与除零保护，坐标用 `.toFixed(2)`。"""


def generate_shared_base_code(
    *,
    plan: dict[str, Any],
    safe_area: dict[str, int],
) -> tuple[str, dict[str, Any]]:
    """Generate shared scene code for use across shots."""
    payload = {
        "film_title": plan["title"],
        "genre": plan.get("genre", "science"),
        "theme": plan["theme"],
        "visual_bible": plan.get("visual_bible", ""),
        "shared_rig_description": (plan.get("shared_rig") or {}).get("description", ""),
        "safeArea": safe_area,
        "shot_summaries": [
            {"id": s["id"], "title": s.get("title", ""), "visual_brief": s["visual_brief"]}
            for s in plan["shots"]
        ],
    }
    if plan.get("diagram"):
        payload["diagram"] = plan["diagram"]
        payload["layer_rule"] = "共享舞台仅绘制固定背景，不绘制 tracks 中的物体。各镜单独控制这些物体。"
        for info, shot in zip(payload["shot_summaries"], plan["shots"]):
            info["tracks"] = shot["tracks"]
    if plan.get("visual_brief"):
        payload["visual_brief"] = plan["visual_brief"]
        payload["storybook_rule"] = (
            "必须严格按 visual_brief 的 palette、lighting 与 characters 外观绘制共享舞台和 renderHero(x, y, pose)。"
            "prop_conservation 中的唯一道具严禁写死在 backdrop 里，须在共享基座中统一绘制（作为 renderHero 的 pose 参数或统一函数），"
            "确保跨镜造型 100% 一致、每镜唯一出现一次，且手持道具杆/柄不得遮挡或切过角色面部五官。"
        )
    user_msg = (
        "请为以下多镜头动画编写跨镜共享基座 `SHARED_COORDS` 和 `function renderSharedBase(ctx, opts = {})`：\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n\n只输出纯 JavaScript 代码。"
    )
    return chat_code(
        stage="codegen:shared_base",
        messages=[
            {"role": "system", "content": SHARED_BASE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=16000,
        temperature=0.2,
    )


def build_shot_codegen_prompt(
    *,
    plan: dict[str, Any],
    shot: dict[str, Any],
    shot_index: int,
    total_shots: int,
    duration: float,
    anchors: dict[str, dict[str, float]],
    safe_area: dict[str, int],
    assets_summary: dict[str, Any],
    shared_base_code: str | None = None,
) -> list[dict[str, Any]]:
    """Build the code generation prompt for one shot."""
    payload: dict[str, Any] = {
        "film_title": plan["title"],
        "genre": plan.get("genre", "science"),
        "visual_bible": plan.get("visual_bible", ""),
        "theme": plan["theme"],
        "shot_position": f"{shot_index + 1} / {total_shots}",
        "shot_id": shot["id"],
        "shot_title": shot.get("title", ""),
        "narration": shot["narration"],
        "visual_brief": shot["visual_brief"],
        "duration_seconds": duration,
        "safeArea": safe_area,
        "anchors": anchors,
        "available_assets": assets_summary,
        "has_shared_base": bool(shared_base_code),
    }
    parts = [
        "请为以下分镜编写高质量的 `function renderShot(t, ctx)` 纯 JavaScript 代码：\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    ]
    if plan.get("diagram"):
        parts.append(
            "\n原题及整幅示意图的色块参考（box 为左上右下，横纵分别归一到 0..1000，含描边）："
            + json.dumps(plan["diagram"], ensure_ascii=False)
            + "\n本镜物体 tracks：" + json.dumps(shot["tracks"])
            + "\n接触对 contacts：" + json.dumps(shot.get("contacts", []))
            + "\n按原题逐件绘制 SVG。每个物体只画一次，用 <g data-track=\"键名\"> 包住实体，"
            "不要包括投影、光线、文字、轨迹或其他物体。质检在浏览器实测这些组，禁止用占位框。"
            "move 组中心明显移动，fixed 组中心全程固定，turn 组在带标记的 g 上直接旋转，present 至少出现一次。"
            "接触对必须实际相接。使用各自几何边缘算接触时刻，此前被撞方不得提前动，"
            "可在相切处短暂停留。只旋转受力物体，支撑面独立。分拣或停车按实体宽度算目标和间距。"
            "多个图解视图从同一时间参数计算，不得让字幕替代动作。重复物体（如停泊木船、护栏、波纹）请用简短 helper 函数或循环生成，单镜代码控制在 260 行以内。"
        )
        diagram = plan["diagram"]
        if "bounce" in diagram.get("interactions", []):
            parts.append(
                '\n在弹跳球的实体 data-track 组加 data-motion="ball"，地面实体单独标 data-motion="ground"。'
                '地面用水平线或矩形，不含支架、平台和筐。按含描边的外边缘计算球底与地面顶边，'
                '落地停留约0.06秒（误差≤0.5px），再以抛物线反弹。全程不穿地，筐底和地面顶边相齐。'
                '两球碰撞按外半径之和相切，受撞球此前静止，接触后再启动。'
            )
        if "unhook" in diagram.get("interactions", []):
            parts.append(
                '\n按初始左右给两套吊装编号1、2，跟随箱子不换号。每套在可见吊钩本体、箱体（含吊环）、'
                '目的台面分别标 data-motion="hook1"、data-motion="load1"、data-motion="pad1"，第二套用2。'
                '不包含绳索、阴影或支腿。钩尖接触吊环再起吊。先让箱底落在目标平台顶面（含描边误差≤0.5px），'
                '再打开吊钩上收至少20px，最后两箱停稳、两钩悬空，保持至少0.5秒。'
            )
        if diagram.get("source_mode") == "photo_multi_object" and "袋" in diagram["request"]:
            parts.append(
                "\n球桌、目标袋口和各球同时入画，按原构图完整展示运动路径，保持透视和大小关系。"
                "球心连续移向真实袋口，表面标记按滚过的弧长旋转，到袋口后才由袋沿逐渐遮住并下沉。"
                "保留球的真实运动组供检测。静止球各画一次，灯光和桌面不带球的副本。"
            )
    if plan.get("visual_brief"):
        parts.append(
            "\n原绘本视觉摘要与道具单物守恒约束（必须严格还原原图配色、角色外形，禁止把唯一道具重复画两份，且所有道具状态变化须在画面上真实呈现而非靠字幕代替）："
            + json.dumps(plan["visual_brief"], ensure_ascii=False)
        )
    if plan.get("standing_wave"):
        parts.append(
            "\n人物由引擎绑定原图并完成挥手，不需要自行裁剪或重画任何部位。全片固定人物位置和大小，"
            "每帧仅调用一次 ctx.renderAnimatedSubject(t,640,550,420*ctx.assets.subject.aspect,420,"
            "{locomotion:{distance:0,total:1,direction:1,flight:0}})，直接置于背景上方。"
        )
    if plan.get("continuity_request"):
        parts.append(
            "\n原题全文：" + plan["continuity_request"]
            + "\n完整故事共享一套 JS 绘制函数和时间轴。每个角色只定义一次，物种、毛色、衣着、比例、配饰不变。"
            "按 t 算出角色和唯一道具的世界坐标与归属，再由视角投影。换季或换景时保留构图基准、角色及道具状态。"
            "道具从手到环境、再到另一只手只画一遍。先走近屈身，再让手腕与握点重合，接触后才随手移动，放稳后松手收回。"
            "勿伸长手臂跨越障碍。走路要交替屈膝、支撑脚锁地，转身和收步要连续。"
            "分屏同步时共用一个事件时刻，双方同时停顿至少0.45秒，动作结束再合屏。"
            "若有回放，两种机位重现同一事件，复用动作相位和显眼的环境标志，第二视角清晰展示此前被遮挡的关键接触及结果。"
            "交接、打结等关键动作避开脸，给接触点留清楚的近景和停顿。只执行原题要求的叙事方式。"
        )
    if assets_summary.get("subject", {}).get("eye_focus") and shot.get("eye_view") not in ("zoom", "pixels"):
        parts.append(
            "照片必须直接用 <image href=.../> 显示 ctx.assets.subject.data_uri，禁止用 renderHero 或 #subject。"
            "清晰度对比镜头直接从双栏开始，不重绘上一镜的眼睛或像素放大镜，必须分别直接使用 ctx.assets.subject.data_uri 和 ctx.assets.subject.low_res_data_uri"
            "（已真实下采样，请加 style='image-rendering:pixelated'），等大并排。")
    if shot.get("eye_view") in ("zoom", "pixels") and assets_summary.get("subject", {}).get("eye_focus"):
        parts.append(
            f"强制契约：每帧直接拼入 ctx.renderEyeLens(t, '{shot['eye_view']}', ctx.width/2, ctx.height*0.44, Math.min(ctx.width,ctx.height)*0.35) "
            "返回的完整SVG组。传原始秒数t。该函数已完成真实照片、圆形放大镜边框和运镜或像素动画。"
            "只需绘制背景，不另画主体、网格或放大镜，不变换或遮挡此组。")
    if shared_base_code:
        parts.append(
            "\n\n### 本片已预置的跨镜共享基座与主角代码（运行时可直接调用 `ctx.sharedBase(opts)`、`ctx.sharedCoords` 和 `ctx.renderHero(x, y, pose)`）\n"
            f"```js\n{shared_base_code}\n```\n"
            "请务必直接复用 `ctx.sharedBase(opts)` 的 `defs`/`backdrop`/`foreground` 并严格遵循前后遮挡层序；若 `renderHero` 已定义主角，务必调用 `ctx.renderHero(x, y, pose)` 保持跨镜角色 100% 统一！"
        )
    parts.append("\n\n请直接输出完整可执行的 JS 代码（必须包含 `function renderShot(t, ctx)`）。")
    return [
        {"role": "system", "content": CODEGEN_SYSTEM},
        {"role": "user", "content": "".join(parts)},
    ]


def generate_shot_code(
    *,
    plan: dict[str, Any],
    shot: dict[str, Any],
    shot_index: int,
    total_shots: int,
    duration: float,
    anchors: dict[str, dict[str, float]],
    safe_area: dict[str, int],
    assets_summary: dict[str, Any],
    shared_base_code: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Generate animation code for a single shot."""
    messages = build_shot_codegen_prompt(
        plan=plan,
        shot=shot,
        shot_index=shot_index,
        total_shots=total_shots,
        duration=duration,
        anchors=anchors,
        safe_area=safe_area,
        assets_summary=assets_summary,
        shared_base_code=shared_base_code,
    )
    return chat_code(
        stage=f"codegen:{shot['id']}",
        messages=messages,
        max_tokens=32000 if plan.get("continuity_request") else 24000,
        temperature=0.25,
    )


def edit_shot_code(
    *,
    shot_id: str,
    previous_code: str,
    edit_note: str,
    narration: str,
    duration: float,
    anchors: dict[str, dict[str, float]],
    cues: list[dict[str, Any]],
    safe_area: dict[str, int],
    shared_base_code: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Targeted single-shot revision preserving voiceover timing and sharedBase consistency."""
    ctx_info = {
        "shot_id": shot_id,
        "narration": narration,
        "duration_seconds": duration,
        "anchors": anchors,
        "subtitle_cues": cues,
        "safeArea": safe_area,
    }
    parts = [
        f"请对分镜 `{shot_id}` 的现有 `renderShot(t, ctx)` 代码进行**定向精修**。\n\n",
        f"### 本次修改要求（必须逐条落实到具体坐标与时间曲线）\n{edit_note}\n\n",
        f"### 本镜精确音频时间轴与字幕时刻（不可更改时长）\n```json\n{json.dumps(ctx_info, ensure_ascii=False, indent=2)}\n```\n\n",
    ]
    if shared_base_code:
        parts.append(
            f"### 共享基座代码（务必继续调用 `ctx.sharedBase(opts)` 与 `ctx.renderHero(x, y, pose)`）\n```js\n{shared_base_code}\n```\n\n"
        )
    parts.append(
        f"### 当前分镜代码\n```js\n{previous_code}\n```\n\n"
        "请直接输出修改后的完整纯 JavaScript 代码（必须包含 `function renderShot(t, ctx)`）。"
    )
    return chat_code(
        stage=f"edit:{shot_id}",
        messages=[
            {"role": "system", "content": CODEGEN_SYSTEM},
            {"role": "user", "content": "".join(parts)},
        ],
        max_tokens=16000,
        temperature=0.2,
    )


def repair_shot_code(
    *,
    shot_id: str,
    previous_code: str,
    issues: list[str],
    safe_area: dict[str, int],
    attempt: int,
) -> tuple[str, dict[str, Any]]:
    """Send exact L1/L2 diagnostic errors back to GPT-6.3 for targeted code repair."""
    issue_block = "\n".join(f"- {item}" for item in issues)
    user_msg = (
        f"你为分镜 `{shot_id}` 编写的 `renderShot(t, ctx)` 未通过自动质检（第 {attempt} 轮修复）。\n\n"
        f"### 检测到的具体问题\n{issue_block}\n\n"
        f"### 安全区要求\n{json.dumps(safe_area)}\n"
        "- 请定向修复上述所有问题（调整冲突文字的 x/y 坐标、缩小字号或分行、确保不重叠且不侵入 y > 585 的底部字幕区、修复语法/NaN 错误）。\n"
        "- 保留原有的高水准视觉美术与音画锚点节奏，不要偷工减料删掉核心图解。\n"
        "- 输出修复后的完整 JavaScript 代码（必须包含 `function renderShot(t, ctx)`）。\n\n"
        f"### 原代码\n```js\n{previous_code}\n```"
    )
    return chat_code(
        stage=f"repair:{shot_id}:r{attempt}",
        messages=[
            {"role": "system", "content": CODEGEN_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=32000 if len(previous_code) > 35000 else 16000,
        temperature=0.15,
    )
