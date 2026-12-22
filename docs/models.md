# 模型与本地推理

## SVG 基础模式

基础模式直接使用 [Unlimited Motion 的轮廓绑定](https://github.com/unlimited-design/unlimited-motion/blob/1928efdd677dadae49d974e957496e3112d3220d/unlimited_motion/autobind.py) 和 [骨骼求解](https://github.com/unlimited-design/unlimited-motion/blob/1928efdd677dadae49d974e957496e3112d3220d/unlimited_motion/rig.py)。工作台通过 `motion/classic.py` 与 CLI 共用 `motion/cli/autobind.py` 和 `motion/cli/rig.py`。工作台用内置动作轨道生成 `take.json`，由 Score 采样和 Stage 渲染。单主体 SVG 可直接使用，轮廓法无需 DWPose、Qwen、GPT 或转换权重。上传 PNG/JPG 时独立选择转 SVG 服务。本地转换需安装 MLX Q8。

| 主体 | 支持的动作和参数 |
| --- | --- |
| 动物 `animal` | 小跳后落地 `hop`、好奇歪头 `tilt`、轻轻点头 `nod` |
| 人物 `human` | 小跳后落地 `hop`、好奇歪头 `tilt`、挥手问好 `wave` |
| 器物 `object` | 小跳后落地 `hop`、轻轻摇摆 `sway`、悬浮后停稳 `float` |

建议使用主体完整、背景透明、肢体分明的画稿。带 `data-bone` 的分层素材要与对应骨架匹配。轮廓法只估算关节位置，遮挡或坐姿可能影响发力感。正面动物跳跃在检测到成对前爪时使用连续网格，直接由 SVG 生成表面。要按描述编排或分开驱动多个主体，请改选本地或云端 AI。

向 `POST /api/svg-motion/preflight` 发送以下参数即可试用预检。正式提交到 `POST /api/svg-motion` 时补充 `image_b64`。基础模式的动作由 `preset` 指定，可以省略 `topic`。如填写，须与预设中文名一致。

```json
{"image_name":"animal.svg","kind":"animal","planner":"basic","preset":"hop","recognizer":"structure","driver":"rig","duration":5,"aspect":"9:16","audio":"foley","background":"studio","cloud_consent":false,"approved_services":[]}
```

## SVG 本地模型和系统配音

准备可执行的 `llama-server` 和 Studio 启动说明中列出的媒体依赖。在虚拟环境中执行 `python -m studio.local_model`，下载 [Qwen3-VL-4B-Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) 的 Q4_K_M 权重与 F16 视觉投影文件。命令会校验 SHA-256，重复执行会检查已有文件。已有权重也可以放在下表指定的目录，需与 `studio/local_model.py` 锁定的文件名和摘要一致。权重和成片均不进入源码包。

| 可选配置 | 默认值 | 用途 |
| --- | --- | --- |
| `QWEN_VL_DIR` | `.models/qwen3-vl-4b` | 权重与投影文件所在目录，支持绝对路径或相对项目根目录 |
| `SYSTEM_VOICE` | `Tingting` | 从 `say -v '?'` 选择已安装的中文语音 |

Qwen3-VL 仅用于 SVG 动效的本地图层识别与动效编排。模型通过独立回环端口、临时鉴权和离线模式运行，每次推理完成或失败即关闭。系统配音独立于 SVG 模型，需 macOS 的 `say` 和已安装的语音。

## 常规生成的组合与授权

常规生成只使用 OpenRouter 的 GPT-6.3 Astra。`provider` 为 `openrouter`，省略时使用同一服务，明确指定 `local` 或其他模型会被拒绝。配音可选 `system`、`minimax`、`edge`。带图策略与配音相互独立。模型或配音失败会报错，不会替换为其他服务。Edge-TTS 走 Microsoft 在线服务，无需密钥。两种在线配音都只接收旁白和语音参数。系统配音按实际句子时长对齐字幕，句内锚点为估计值。

| 带图策略 | 执行与数据范围 |
| --- | --- |
| `original` | 原图在本机运镜，保留全图和细节。编导使用最长边 896 像素的缩略图，需单独授权 OpenRouter 看图。眼部特写要求能定位双眼和高光。 |
| `auto` | OpenRouter 按内容识图、分层或绑定，插画风格请求可能调用 Seedream。 |
| `auto_stride` | 本机识别站姿人物或四足动物、生成步态。需安装相应的姿态权重。OpenRouter 编导另需看图授权。绑定失败会停止。 |
| `diagram` | 本机测量平面色块。OpenRouter 编导接收布局摘要。 |
| `cutout` | 本机去背，提取透明主体。OpenRouter 编导接收主体特征与色板。 |
| `illustrate` | OpenRouter 接收主题和参考图，生成 Seedream 插画，再在本机去背。 |
| `illustrate_svg` | 增加千帆授权，把去背后的插画转为 SVG。 |
| `stylized_rig` | 多关节矢量角色。OpenRouter 根据主体特征生成角色和动作代码。 |

不带图时选择 `auto` 或 `original`。带图时的原图运镜、自动步态采用云端结构化分镜和本机合成，支持 1 到 6 镜、12 到 30 fps，暂不提供云端代码返修与单镜精修。云端代码流程可选择 L3 审片，另需确认发送符合条件的渲染抽帧。其他入口的服务选择保持不变。

### 工作台接口

1. 发送 `POST /api/generate/preflight`，提供 `topic`、`provider`、`image_mode`、`tts`、`has_image` 和 `l3_audit`。此步无需发送图片。返回 `services` 和 `errors`。预检检查本地工具与所需环境变量的存在和格式，不会联网试用密钥。账号权限、配额和密钥有效性以服务实际回包为准。
2. 有错误时先按提示修复。有云端服务时，逐项展示名称和数据范围，取得当次授权后再提交。`POST /api/generate` 使用相同参数，带图时附加 `image_name` 和 `image_b64`。仅在完成授权后设置 `cloud_consent=true` 并将获准的服务 ID 放入 `approved_services`。后端按实际图片和选择重新检查，缺项会在创建任务前停止。
3. 续跑时用 `{"resume_id":"任务编号"}` 预检，重新取得本次许可，再向 `POST /api/jobs/resume` 发送 `id` 和授权字段。服务端只使用原任务保存的模型、策略、配音和帧率等选项。旧版本地任务可查看已有成片，不能续跑或改用云端继续原任务。如需重新生成，请选择当前支持的模型新建任务。单镜精修用 `{"edit":true}` 预检，并将新的授权交给 `/api/edit`。

任务位于 `runs/open_motion/studio_jobs/<任务编号>/`。结构化路径的 `local-plan.json` 记录分镜、素材和推理回执，续跑可复用相同请求的分镜。`timeline.json` 记录时间，`evidence.json` 记录模型、实际配音和成片摘要。请勿公开任务目录。

## 图片创意动画

普通创意动画和 Q 版人像预览都只使用 OpenRouter 的 GPT-6.3 Astra。表单先向 `POST /api/creative/preflight` 发送 `{"provider":"OpenRouter"}`，预览人像时另带 `"portrait":true`。预检无需图片、创意描述或密钥。服务返回 `services` 和 `errors`，缺少配置时页面阻止上传。

确认后才向 `POST /api/creative` 或 `POST /api/paper-portrait/start` 发送图片，使用 `provider="OpenRouter"` 和 `cloud_consent=true`。服务端再次校验模型、授权和密钥，失败时不会创建任务或启动人像预览。已确认的人像可在本机合成剪纸动画，无需再次识图。

## 云端服务与骨骼识别

如根目录没有 `.env`，复制 `.env.example` 为 `.env`。按页面提示填写缺少的项目，每行一项，然后重启工作台并刷新页面。已设置的进程环境变量优先。不要把密钥放进工作台表单、命令行参数、样例或任务描述中。

| 功能 | 变量 | 说明 |
| --- | --- | --- |
| 云端编导、识图和生图 | `OPENROUTER_API_KEY` | 文本编排使用 `openai/gpt-6.3-astra`，指定的视觉审查使用 `deepseek/deepseek-v4.1-flash`，Seedream 图片使用 `bytedance-seed/seedream-4.5` |
| API 自动绑定 | `OPENAI_API_KEY` 或 `OPENROUTER_API_KEY` | 前者请求 `gpt-5-mini-2025-08-07`，后者请求 `openai/gpt-5-mini`，实际模型以服务回执校验 |
| 云端转 SVG | `QIANFAN_API_KEY` | 千帆 unlimited-svg |
| 语音 | `MINIMAX_API_KEY` | MiniMax 配音。Edge TTS 也需要网络。可用语音以生成页为准 |

密钥存在只代表配置已读取。模型访问权限、响应格式和费用由服务商决定。未授权公开的图片只在本地处理。如需使用云端识图或抽帧审查，须事先确认授权和图片的公开范围。

## 自动绑定

打开 Open Motion Studio 的 `/rig` 页面，默认走本机推理。将合法取得的权重放到 `~/.cache/rtmlib/hub/checkpoints/`。

| 任务 | 文件 |
| --- | --- |
| 检测 | `yolox_m.onnx` |
| 人体关键点 | `rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.onnx` |
| 四足关键点 | `vitpose-b-apt36k.onnx` |

独立 Linux 运行环境可以在启动进程前导出 `MOTION_RIG_RUNTIME`，在其 `runtime/` 放置兼容的运行库，在 `weights/` 放置模型。参考 `requirements-rig-linux.lock` 的平台限制。

选择 API 后需要再次勾选本次图片授权。后端先规范化图像，再请求 17 个关节、置信度与主体框。回执不符、未授权或未配置时会报错。接触或画稿检查未通过时保留骨架与警告，不生成误导性的预览。API 姿态识别只适用于自动绑定入口。其他抠图、分层和本机姿态处理走各自的本地实现。

## SVG 与图片处理

### 安装和运行

在 Apple Silicon 上使用 Python 3.12 和 Metal。首次安装需要网络，模型放在被忽略的 `.models/` 下，打包时排除。工作台生成不会自动下载这两个模型。

```sh
source .venv/bin/activate
brew install llama.cpp
python -m studio.local_model
python -m motion.metal
./scripts/motion studio
```

[Unlimited-SVG MLX Q8](https://huggingface.co/anionex/Unlimited-SVG-MLX-Q8) 使用百度 Unlimited-SVG 的 8 位权重。安装器按固定版本下载七个分片、配置、分词器及模型许可，使用 `runtime/metal/q8.sha256` 校验。`UNLIMITED_SVG_Q8_DIR` 默认指向 `.models/unlimited-svg-q8`，目录内含 `venv/`、`weights/`、`ready.json` 和矢量缓存 `traces/`。安装中断后重复执行安装命令可继续下载。缓存包含上传图片生成的 SVG，需要清除本地素材时也请清理对应缓存。

### 各环节的数据范围

| 环节 | 本机路径 | 可选在线路径 |
| --- | --- | --- |
| 插画预处理 | 关闭，使用原图 | Seedream 接收原图与插画指令 |
| SVG 转换 | MLX Q8 或直接导入已有 SVG | 千帆或 GPT-6.3 接收处理后的图片或物品分块 |
| 图层识别 | Qwen3-VL 读取矢量预览，或直接读取已有分组 ID | GPT-6.3 接收 SVG 预览、图层摘要与动作描述 |
| 动效编排 | 基础模式读取本地预设，或由 Qwen3-VL 根据识别结果和可用图层或骨骼输出关键帧 | GPT-6.3 接收文字指令、识别结果和结构摘要 |
| 驱动、声音和导出 | 原生图层、骨骼或双路对比。本机拟音、配乐或静音。MP4 或透明 WebM | 无 |

选择已有 SVG 会跳过插画和位图转换。多物品仅用 AI 图层动效。AI 编排的人物骨骼驱动需要完整正面姿态及本机 DWPose 权重。矢量模型对照片会产生插画化重绘，未必保留每一处花纹或提供完整分层。头部与身体共用轮廓时，可用识别结果驱动矢量控制点。复杂符号需先在绘图工具中展开为路径。

表单调用 `POST /api/svg-motion/preflight`，提交文件名、动作和选项，不含图片内容。接口返回 `services` 和 `errors`，只检查本机配置。`POST /api/svg-motion` 会重新校验。在线步骤需要 `cloud_consent=true` 和逐项匹配的 `approved_services`。仅本地时使用 `false` 和空数组。云端授权仅对本次任务有效。密钥在服务端读取，预检不验证账号额度。

API 参数 `engine` 可选 `mlx-q8`、`qianfan`、`gpt-6.3`。`recognizer` 可选 `local`、`structure`、`openrouter`。`planner` 可选 `basic`、`local`、`openrouter`。选择 `basic` 时，识别固定为 `structure`，驱动固定为 `rig`，位图默认使用 `mlx-q8`。`driver` 的兼容值 `gpt` 表示原生图层驱动，实际编排模型由 `planner` 决定，另有 `rig` 和 `both`。界面默认基础模式。API 客户端应显式指定模型。省略 `planner` 时沿用旧版默认值（千帆、已有结构、OpenRouter 编排），未授权会停止。

透明通道和本地轮廓提取不需要 API 密钥。macOS 可通过 Swift 使用系统抠图。可选的 BiRefNet 需要另行安装 rembg 和相应权重。请勿将权重、缓存、个人素材或任务数据放进源码包。

## 原版 Agent Skill 与半身动效

`planner=agent` 接受单主体图片或 SVG。工作台先按所选转换路径准备 `actor.svg`，再用原版 CLI 的 `make --svg` 制作预览。只有这一步编排使用 Codex CLI 的登录状态，不读取 Studio 云端模型密钥。它需要支持 `exec --ephemeral --no-subagents --ignore-user-config` 的版本。没有可用的 CLI 或脚本校验失败时，任务会停止。

- 预检使用 `POST /api/svg-motion/preflight`。使用 `recognizer=structure`、`driver=rig`、`background=mountain`、`audio=score` 或 `none`。默认先检查动作。明确传入 `auto=true` 才直接导出。
- 正式提交使用 `POST /api/svg-motion`。需授权 `agent-director` 以及预检列出的其他服务。Codex 编排接收动作描述、时长、比例、主体类型、关节名称及公开 Skill 资料。原图、SVG 与预览帧不发给 Codex。可选云端转换和插画预处理仍需要发送图片。
- 默认返回任务后轮询 `/api/jobs`，状态为 `awaiting-review` 时查看 `/api/agent/{id}/{review_version}/action-check.mp4`。同路径可取 `staging-review.jpg`、`binding.html`、`binding-report.json`、`rig.json` 和 `take.json`。仅向同源工作台开放修改请求。
- 向 `POST /api/agent/{id}` 提交 `{"action":"check","version":1,"rig":...}` 或传入 `take`，生成新版本。也可用 `feedback` 提交文字意见，此时再次传入 `cloud_consent=true` 和 `approved_services=["agent-revise"]`，会发送当前动作文件和修改意见。Agent 只输出数据。工作台校验版本、时长、关节和内置场景，执行原版 `check`，不执行返回的命令。
- 审完当前版本，发送 `{"action":"approve","version":2}` 触发 `finish --approve`。实际版本号以队列为准。角色、骨架、脚本或场景指纹变化后需要重新预览。

分层半身像建议保留独立的脸、头发和衣服分组。原生图层驱动会查找嵌套分组，按画稿范围取景，保留 `director.json` 与约束后的 `motion.json`。起跳时检测蓄力、上升与复位，头发使用单独的滞后轨道。半身像只能表现头肩动作，无法验证脚部接触。需要完整跳跃时请提供全身画稿。
