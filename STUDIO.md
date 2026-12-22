# Open Motion Studio

用文字、图片或 SVG 制作动画，管理成片和精修单个镜头。自动骨骼支持本机推理和可选的 API 识别。

## 本地数据与执行范围

工作台只监听回环地址。常规生成在独立的 Node 子进程执行模型给出的镜头代码，并限制文件读写、子进程及执行时间。建议使用最新 Node.js 24 LTS 或更新版本。macOS 还使用系统沙箱限制镜头子进程写文件和联网。浏览器渲染页阻止外部资源。各平台隔离能力有差异，处理不可信项目请使用独立低权限环境，不要将工作台端口转发至公网。

常规生成和 SVG 表单将图片草稿保存在当前浏览器，点击「移除图片并清除草稿」可移除该副本。任务素材和输出在本机 `runs/open_motion/`。从队列移除记录会保留文件，删除视频可撤销。彻底清理时请先停止任务，再删除对应的本机任务目录及不需要的矢量缓存。项目和模型的许可范围见 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 本机启动

建议使用 Python 3.12、Node.js 24、FFmpeg、FFprobe 和 Chrome 或 Chromium。浏览器装在其他位置时，用环境变量 `OPEN_MOTION_CHROME` 指定可执行文件。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
chmod 600 .env
./scripts/motion studio
```

也可以在仓库根目录执行 `python -m studio.web`。两个命令启动同一服务，任选一个即可。默认端口为 8765，仅限本机访问。指定其他端口可使用 `./scripts/motion studio --port 8766`。

| 页面 | 用途 |
| --- | --- |
| [新建生成](http://127.0.0.1:8765/create) | 常规生成、SVG 动效、图片创意动画和任务队列 |
| [全部成片与单镜精修](http://127.0.0.1:8765/library) | 浏览成片、修改单个镜头 |
| [自动骨骼](http://127.0.0.1:8765/rig) | 默认本地识别，也可以选择 API 并单次授权 |

## 常规生成与图片创意动画

两个入口都通过 OpenRouter 调用 GPT-6.3 Astra，在本机合成并导出视频，无需下载 Qwen 或 MLX 权重。在项目根目录的 `.env` 中填写 `OPENROUTER_API_KEY`，重启工作台并刷新页面。也可以在启动前设置同名环境变量。

常规生成可独立选择带图策略和配音。系统配音使用 macOS 的 `say`，可用 `say -v '?'` 查看已安装的语音。Edge-TTS 需要联网，MiniMax 还需 `MINIMAX_API_KEY`。自动步态另需安装姿态权重。

| 选择 | 会发送给云端的内容 |
| --- | --- |
| 常规生成，保留原图和系统配音 | OpenRouter 接收主题和参考图缩略图，原图在本机运镜 |
| 常规生成，插画去背转 SVG 和 Edge-TTS | OpenRouter 接收主题和图片，千帆接收去背插画，Microsoft 接收旁白和语音参数 |
| 图片创意动画与 Q 版人像 | OpenRouter 接收规范化参考图和创意描述或造型要求 |

缺少所选服务的配置时，表单会列出变量名。提交时先检查配置，再逐项确认发送内容。缺少配置或取消授权都不会创建任务。旧版本地成片可继续播放，旧本地任务不会自动切到云端续跑。详见[模型与发送范围](docs/models.md#常规生成的组合与授权)。

## SVG 动效

进入[SVG 动效](http://127.0.0.1:8765/create?mode=svg)，默认使用基础模式。上传一张单主体 SVG，选择主体类型、预设动作和时长，即可在本机导出。基础模式使用 Unlimited Motion 的轮廓绑定、骨骼求解和关键帧。已有 SVG 无需模型权重和 API Key。

| 动效编排 | 适合的任务 |
| --- | --- |
| 基础模式 | 动物小跳、人物挥手、器物摇摆等预设动作 |
| 本地 AI · Qwen3-VL | 用自然语言编排，按需选择图层识别和驱动方式 |
| 云端 AI · GPT-6.3 | 使用 OpenRouter 编排，需设置 `OPENROUTER_API_KEY` |

PNG 和 JPG 需要先转换为 SVG。选择本地 MLX Q8 并关闭插画预处理，可以用动物照片在本机生成「小跳后落地」，无需 Qwen。多物品可用本地 Qwen3-VL 或云端 GPT 编排。单主体还可选择原版 Agent Skill。云端转换、预处理或识别仍会逐项提示授权。

### 可选本地模型

### 原版 Agent Skill

1. 安装并登录 Codex CLI，用 `codex login status` 检查登录。启动工作台的环境需要能找到 `codex`。选择「SVG 动效 → 动效编排 → 原版 Agent Skill · Codex」。
2. 选择单个人物、动物或器物。可导入 SVG，也可先把图片转为 SVG。输入你希望看到的动作。选择时长、比例、配乐或静音。背景使用原版内置场景。
3. 确认云端发送范围。Codex 使用 [原版 Skill](SKILL.md)、[动作文件格式](docs/format.md) 和示例编写 `take.json`。编排只发送文字和结构参数。图片转 SVG 或插画预处理若选用了云端服务，会另行确认发送的素材。
4. 在队列播放动作检查片，左边看动作，右边看关节。打开构图抽帧查看实际镜头。可打开「编辑骨骼」并导出 `rig.json`，也可以下载修改 `take.json`。上传后点「修改并重新检查」。单独改文件不调用模型。提交文字意见需再次授权，旧预览保留。
5. 满意后点「确认当前版本并出片」。如要跳过预览，可在新建任务时勾选「直接出片」。需要完全离线时请选基础模式或本地 AI，并使用本机转换或已有 SVG。

### 本地 AI

本地 SVG 可离线运行，无需云端密钥。Apple Silicon 建议使用 macOS 15 或更新版本和 Python 3.12。在已激活的项目虚拟环境中，按需安装本地识别和编排所用的 Qwen3-VL（约 3.33 GB）以及图片转 SVG 所用的 MLX Q8（约 3.56 GB 及独立推理环境）。

```sh
brew install llama.cpp
python -m studio.local_model
python -m motion.metal
```

安装两个模型后，选择「本地 AI · Qwen3-VL」和「Unlimited-SVG · 本地 MLX Q8」，关闭插画预处理，图层识别选择本地 Qwen3-VL。已有分层 SVG 可以直接导入并选择「读取已有图层」。图层驱动、骨骼驱动和双路对比共用这些选项。多物品使用独立图层。

工作台按步骤列出云端服务并检查所需配置。模型未安装或回执不匹配时会停止。详见[模型与发送范围](docs/models.md#svg-与图片处理)。

## 服务配置

SVG 可单独选择云端转换、识别或编排。仅使用千帆转换时只需 `QIANFAN_API_KEY`。自动骨骼可以只用本机模型，需要另行准备权重。详见[模型与本地推理](docs/models.md)。密钥只写在根目录的 `.env` 或进程环境中，修改后重启工作台。

## 目录

| 路径 | 用途 |
| --- | --- |
| `studio/` | HTTP 服务、任务队列、模型调用和创作流程，界面位于 `static/` |
| `motion/` | SVG 处理、角色与骨骼、动作求解、合成和音效，内置背景位于仓库根目录的 `assets/world/` |
| `runtime/js/` | 浏览器驱动、动作执行、渲染和画面检查 |
| `scripts/` | 启动和平台辅助脚本 |
| `runs/open_motion/` | 本机任务、素材和成片，沿用原路径 |

源码仓库另含 `tests/` 下的 Python 和 JavaScript 测试。测试与打包步骤见仓库的 `docs/validation.md`。发布前请检查模型、素材和第三方软件的许可。不要分享 `.env`、运行目录、个人素材或模型缓存。项目许可见 [LICENSE](LICENSE)。
