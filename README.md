![Unlimited Motion · 为角色绑定骨骼，逐帧编排动作。](docs/brand/cover.png)

[Unlimited Design](https://github.com/unlimited-design)　/　[Studio](https://github.com/unlimited-design/unlimited-studio) · **Motion** · [Bench](https://github.com/unlimited-design/motion-bench)　　 [![渲染和测试](https://github.com/unlimited-design/unlimited-motion/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/unlimited-design/unlimited-motion/actions/workflows/ci.yml)

**Unlimited Motion** 是二维动画引擎。用 Agent 描述表演，用 CLI 渲染成片，或把引擎接入自己的应用。想让角色晚半拍回头？保留同一份画稿和骨架，在动作脚本里调一下时间就好。

[**快速开始 →**](#快速开始) · [Agent Skill](SKILL.md) · [示例](#样片与可编辑工程) · [SVG 人像语音驱动](#驱动-svg-人像说话) · [接口 v1](docs/engine.md)

[![Last Light 动画预览，背灯的狐狸沿渡槽奔向星盘。点击查看有声成片。](docs/media/cover.webp)](docs/media/last-light.mp4)

**Last Light** · [12 秒成片](docs/media/last-light.mp4) · [画稿](assets/cast/courier.svg) · [骨骼](examples/last-light/rig.json) · [动作](examples/last-light/take.json)

想用图形界面做片？打开 [Unlimited Studio](https://github.com/unlimited-design/unlimited-studio#打开工作台)。如果要比较两版动作，使用 [Motion Bench](https://github.com/unlimited-design/motion-bench#对比两版成片)。

## 快速开始

**通过 Agent 创作。** 将仓库安装到支持执行脚本的客户端技能目录，按 [SKILL.md](SKILL.md) 运行。可以先试一句具体的导演指令。

> 用这张图做五秒动画。像是有人从右边叫他，他先转头，肩膀晚一点跟上。最后一秒停住，镜头别推。先让我看看骨架。

**通过命令行出片。** 准备 Python 3.10 或更高版本（含 venv 和 ensurepip），也可使用 uv。以下示例使用仓库里的分层 SVG，首次运行会准备渲染依赖，无需模型权重或 API Key。

```bash
git clone https://github.com/unlimited-design/unlimited-motion.git
cd unlimited-motion
./scripts/motion install --render-only
./scripts/motion make --svg assets/cast/wayfinder.svg --kind human \
  --take examples/mountain-greeting/take.json --job runs/greeting --auto
```

打开 `runs/greeting/film.mp4` 查看 5 秒挥手示例。`--auto` 会直接出片。需要先看动作预览时，去掉该选项，按提示检查后再完成导出。

| 下一步 | 打开 |
| --- | --- |
| 换成自己的 PNG 或 JPEG，准备本地矢量模型 | [图片输入与安装](#图片输入与安装) |
| 移动关节、修改动作节奏或相机 | [工程格式](docs/format.md) · [人物改片过程](#同一张人像的三轮修改) |
| 在其他应用中使用动作预设、分层 SVG、竖屏和本地 MLX Q8 | [引擎与验证](docs/engine.md) · [接口声明](motion/interface.json) |

## 驱动 SVG 人像说话

同一段台词里，开口、收圆和停顿各有节奏。Motion 在本机读取单声道 16 位 PCM WAV 和词时间戳，按实际帧率输出张口幅度 `open`、圆唇程度 `round` 和眉部重音 `accent`。这些数值是声学估计，精度有限。

| 场景 | Python 接口 | 时间基准 |
| --- | --- | --- |
| 一段台词，例如剪纸人像 | `portrait_speech_drive` | 词时间戳相对整段音频 |
| 一位讲解员跨多个镜头 | `portrait_timeline_drive` | 每镜的起点相对全片，词时间戳相对本镜 |

[Studio 讲解员](https://github.com/unlimited-design/unlimited-studio#让角色开口讲解)负责造型、配音和画面合成。它用这些参数改变 SVG 五官路径。接入其他应用时，需要为角色准备可驱动的路径，并提供配音与时间戳。

[查看输入和帧率约定](docs/engine.md#svg-人像语音驱动) · [阅读跨镜测试](tests/test_portrait_speech.py) · [查看实现](motion/speaker_rig.py)

## 同一张人像的三轮修改

在 **Sweet Dreams** 第一版里，男孩只是歪了一下头。第二轮设定有人从右边叫他，他先转头，肩膀晚半拍跟上。第三轮把反应收小，让镜头停下来。下面三版同步播放，可以直接看出同一张画的三种演法。

![同一角色三轮同步回放，从左到右依次为初版、向右侧头、收小幅度并锁定镜头](examples/sweet-dreams/dialogue/comparison.webp)

| 轮次 | 导演和动画师的示例对话 | 实际交付 |
| --- | --- | --- |
| 初版 | **导演**　用这张图做五秒，手插着兜，轻轻歪一下头。先给我看看骨架。<br>**动画师**　他先往画面左边歪头，再回正。可以并排看眼镜和颈部支点怎么动。 | [初版成片](examples/sweet-dreams/contour-preview.mp4) · [看骨架](examples/sweet-dreams/contour-joints.mp4) · [关键帧](examples/sweet-dreams/take.json) |
| 改动作 | **导演**　像是右边有人叫他。往那边反应快一点，停一秒，肩膀晚一点跟。<br>**动画师**　头从 0.55 秒开始动，1.10 秒到 12°，停到 2.10 秒。肩膀晚 0.20 秒起动。 | [第二版成片](examples/sweet-dreams/dialogue/round-2.mp4) · [看骨架](examples/sweet-dreams/dialogue/round-2-joints.mp4) · [关键帧](examples/sweet-dreams/dialogue/round-2.json) |
| 定稿 | **导演**　这个反应有点大，幅度收一半。镜头别推，最后一秒定住，我要拿一帧做封面。<br>**动画师**　头收到 6°，保留那一秒停顿。第 4 秒回正，固定机位收尾，封面取自 4.5 秒。 | [定稿成片](examples/sweet-dreams/dialogue/round-3.mp4) · [看骨架](examples/sweet-dreams/dialogue/round-3-joints.mp4) · [关键帧](examples/sweet-dreams/dialogue/round-3.json) · [封面 PNG](examples/sweet-dreams/dialogue/cover.png) |

这三版共用同一张 [原始 PNG](examples/sweet-dreams/input.png)、一份由人物像素生成的 [SVG](examples/sweet-dreams/contours.svg) 和 [10 骨骼绑定](examples/sweet-dreams/rig.json)。下载仓库后，用浏览器打开[人像绑定编辑器](examples/sweet-dreams/binding.html)，可拖动颈、肩、肘等支点，再导出自己的绑定。三版的矢量母版均由 OpenCV 几何矢量化生成。百度 Unlimited-SVG 的 Metal 入口和本次模型运行状态见[案例与复现命令](examples/sweet-dreams/README.md)。

## 样片与可编辑工程

| 角色 | 人物与动作绑定 | 视频 |
| --- | --- | --- |
| 信使狐狸 · 穿过山口 | [角色 SVG](assets/cast/courier.svg) · [骨骼 JSON](examples/last-light/rig.json) · [离线编辑器](examples/last-light/binding.html) · [绑定报告](examples/last-light/binding-report.json) | [12 秒有声成片](docs/media/last-light.mp4) · [动作预检](docs/media/action-check.mp4) |
| 山口行礼 · 人物挥手 | [角色 SVG](assets/cast/wayfinder.svg) · [骨骼 JSON](examples/mountain-greeting/rig.json) · [离线编辑器](examples/mountain-greeting/binding.html) · [绑定报告](examples/mountain-greeting/binding-report.json) | [5 秒人物成片](docs/media/mountain-greeting.mp4) · [动作预检](examples/mountain-greeting/action-check.mp4) |

两段样片均使用手绘分层 SVG。可以对照成片与动作预检，看画出来的角色如何随骨架运动。下载工程后，用浏览器打开绑定编辑器即可调整关节位置。

## 图片输入与安装

PNG 和 JPEG 需要先生成角色 SVG。默认本地推理要求 Apple Silicon（macOS 15 或更新版本）或 x86-64 Linux 上支持 BF16 的 NVIDIA GPU。首次使用会下载依赖与权重。已有 SVG 可以跳过模型安装。

```bash
./scripts/motion make --image courier.png --kind animal --job runs/my-film --auto
```

把 `courier.png` 换成你的图片路径。首次运行前，请确认当前环境可访问模型源和 GPU。

<details>
<summary><b>完整安装、缓存路径与 GPU 检查</b></summary>

| 安装方式 | 什么时候准备本地推理 |
| --- | --- |
| 让 Agent 安装并初始化，或由宿主执行安装回调 | 宿主在日后执行任务的同一 GPU 环境调用 `scripts/motion install`。返回成功前会验证 SVG 渲染、H.264 编解码，并使用百度模型生成的浮标 SVG 验收。 |
| 客户端只复制或发现技能目录 | 首次处理 PNG/JPEG 时自动准备，用用户的图片直接推理。首次任务需要等待下载，后续任务复用环境和权重。 |
| 只用已有 SVG | 可直接出片。宿主也可用 `scripts/motion install --render-only` 提前验证渲染。 |

宿主需要支持执行脚本，提供 Python 3.10+（含 venv/ensurepip）或 uv，以及可写的用户缓存。冷启动需要能访问依赖和模型源。已有 FFmpeg 和 librsvg 会被复用，缺少时入口会在私有 Python 环境内安装自带 FFmpeg 的 wheel 和 resvg。首次模型推理需要当前进程能访问 Metal（Apple Silicon、macOS 15+）或 BF16 CUDA（x86-64 Linux）。沙箱屏蔽 GPU 时，Agent 应说明当前执行器的限制。接入方可把安装和任务放到同一台已授权的 GPU 执行器。

下面的完整安装会额外验证模型。使用分层 SVG 时可以只做渲染检查。

```bash
./scripts/motion install
./scripts/motion make --svg assets/cast/wayfinder.svg --kind human \
  --take examples/mountain-greeting/take.json --job runs/greeting --auto
```

`doctor` 只检查依赖和设备可见性。`install` 会把测试 SVG 编码成 H.264 再解码一帧。每次显式验收都用浮标做一次全新推理，复用已下载的权重。普通制片请求直接处理用户的输入，已有的同图结果可以复用。要测一次强制重新生成的样片，可由 Agent 运行 [Metal 验收示例](Run-Metal.command)。

Mac 默认使用 `unlimited-svg-mlx==0.1.0` 加载百度原始 BF16 checkpoint，权重文件为 6,672,547,088 字节。模型安装器从固定版本的 ModelScope 或 Hugging Face 拉取，支持断点续传，用 SHA-256 校验权重、配置和 tokenizer。第一次需要联网，之后可以离线推理。已有原始权重也可以指定目录，项目就地校验并读取：

```bash
./scripts/motion setup-model --backend metal --weights-dir /path/to/baidu-bf16
```

`state.json` 的 `actor` 记录模型仓库、修订号、精度、输入和输出 SHA-256。一次全新且成功的 Metal 推理还会记录 `device: metal-gpu`、`cache_hit: false`、模型加载和生成各自的秒数。使用缓存时记录 `cache_hit: true`。看不到 GPU、权重不符或模型生成失败时，命令报错退出。原有的狐狸、人形样片使用手绘 SVG。本文所列的 6.6 秒仅含渲染和编码。目前尚无本项目在真机上完成 BF16 推理的实测耗时。

Mac 上也可显式指定原来的 `--backend mlx` 使用社区 4-bit 适配器。x86-64 Linux 的 BF16 NVIDIA GPU 继续使用 `--backend cuda`。新安装默认写入用户缓存（macOS 的 `~/Library/Caches/unlimited-motion`，Linux 的 `~/.cache/unlimited-motion`，支持 `XDG_CACHE_HOME`）。已有可写的 `.models/` 安装继续复用。宿主可用 `UNLIMITED_MOTION_HOME` 指定位置。参考 [Apple Silicon 工作台](https://github.com/Ziang-Chen/ultimate-svg-metal/tree/c5c8f43c6b90c243e1279d1fac85f82388234723)、[MLX 推理库](https://github.com/Anionex/unlimited-svg-mlx/tree/v0.1.0) 和[百度模型卡](https://huggingface.co/baidu/Unlimited-SVG)。

</details>

## 动作为什么连得起来

**同一只脚有两个坐标。** 髋关节随身体前进，支撑中的脚尖却要短暂停在同一块地砖上。这里用角色走过的距离推进步态相位，再用两节骨骼的逆运动学回求膝盖。镜头慢下来时，脚步也会随位移减慢。步幅超过腿长可达范围时，脚仍会滑。预检里能直接看到这个误差。

**画序也是角色设定的一部分。** 四条腿的远近关系、背包压在哪一层、灯从哪条带子垂下，都存进角色母版。手工分层的部件用刚性父子变换，能保持道具和扣环的形状。面对没有语义标签的模型 SVG，运行时会估算轮廓和足底，给附近骨段分配变形权重。转轴锁不准时，可以明确指定。要让一条被遮住的胳膊大幅挥出，分层补画会比拉伸轮廓自然。

**一次遮挡可以完成一次过场。** 远山、渡槽、路面和近处的旗杆位于不同深度。相机向右走时，旗杆先掠过，山脊只挪了一点。观众凭这种相对速度就能感到自己穿过了山口。预先摆好地标和揭示时机，同一条相机曲线便能从赶路过渡到抵达。相邻节拍共享位置和速度，起跳、收步与停镜各自有连续的轨迹。

角色需要拿起道具或从前景后方经过时，可以在场景里逐帧检查接触与遮挡。[手与道具的接触](docs/format.md#握住抬起交手) · [全身走位与遮挡](docs/format.md#全身走位与遮挡)

<details>
<summary><b>选型与渲染耗时</b></summary>

| 制作需求 | unlimited-motion | Seedance 类生成视频 |
| --- | --- | --- |
| 一个角色演十种节奏 | 复用同一 SVG 与骨架，修改后在本地渲染 | 适合由参考素材引导模型重新演绎画面，生成耗时与费用取决于所选服务 |
| 把抬手延后 0.4 秒 | 移动对应的关节关键帧，身体和场景保留原有素材 | 通过提示或参考视频表达修改，交付前需检查实际动作时序 |
| 连续横移并重复经过同一地标 | 共用世界坐标、角色画序和相机，所以容易保持形象与地理连续性 | 可合成更自由的运镜、视角、材质和动态光照 |
| 镜头绕到身后，雨水打湿衣料 | 需要补背面素材、形变或专门效果 | 更适合需要模型补充新视角、自然运动和环境细节的镜头 |

这条路线的成本优势集中在**首张角色图完成后的反复改片**。本次 Apple Silicon 实测，12 秒样片含 288 帧，720p、24 fps，最终一次完整布景和 H.264 导出约 **6.6 秒**。同一段动作预检编码约 **1.6 秒**。两项均为手绘 SVG 路径实测，排除了模型下载和首次矢量化。渲染默认最多使用四个并行工作线程，可用 `UNLIMITED_MOTION_WORKERS=1` 限制内存占用。仓库未做 Seedance 同机或同价位实测。参见 [Seedance 能力说明](https://seed.bytedance.com/en/seedance2_0)。

</details>

## 开发与维护

| 位置 | 负责的内容 |
| --- | --- |
| [SKILL.md](SKILL.md) | Agent 入口、动作确认和一次到底的交付约定 |
| [格式说明](docs/format.md) | 角色坐标、绑定模式、场景图层、动作曲线和自定义表演 |
| [examples](examples) | 人像三轮改片、狐狸信使和山口行礼的镜头谱、骨骼和成片 |
| [assets](assets) | 三类演员的分层母版、可替换的场景、离线绑定编辑器 |
| [unlimited_motion](unlimited_motion) | 模型适配、轮廓绑定、骨骼、镜头采样、渲染和任务状态 |
| [motion](motion) | 扩展引擎、分层与骨骼运动、动作预设、语音驱动 |
| [runtime/js](runtime/js) | 运动求解、约束与轨迹检查 |
| [tests](tests) | 接触点、镜头连续性、无标签 SVG、预检失效、模型适配契约和 MP4 冒烟测试 |

按[引擎开发环境](docs/engine.md)准备依赖，运行 `python -m pytest -q tests` 和 `node --test tests/js/*.test.mjs`。GitHub Actions 在 Linux 上运行无需下载权重的测试。更换模型后，还需在目标设备上用真实参考图跑一次 `make --image`，查看轮廓、遮罩和关节在大幅动作时是否对齐。Mac 真机验收使用上文的 `Run-Metal.command`，它会强制重新推理并核对生成记录。

代码、原创示例和素材采用 [MIT 许可证](LICENSE)。上游模型和推理环境另有许可，详见[第三方声明](THIRD_PARTY_NOTICES.md)。
