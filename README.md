# unlimited-motion

![Last Light · 信使狐狸穿过山口，抵达黄铜星盘](docs/media/cover.webp)

把一张角色图变成一位可以反复导演的演员。Unlimited-SVG 在本机把参考图绘成 SVG，unlimited-motion 给它绑定关节、安排步伐和视线，再让相机陪它走完一段路。它适合 RPG 过场、角色出场、机关演示，以及需要反复调整节奏的短片。

[狐狸信使 · 12 秒有声成片](docs/media/last-light.mp4) · [同一段表演的动作预检](docs/media/action-check.mp4) · [山口行礼 · 5 秒人形样片](docs/media/mountain-greeting.mp4)

## 看一次，再决定

在 *Last Light* 里，狐狸背着灯穿过渡槽前的小路。走近山口时，一根挂旗的石柱从镜头前掠过。狐狸越过路坎，收步，抬头，远处的黄铜星盘才亮起来。整段只使用一张狐狸母版。片中角色、风景与乐句均为本仓库原创。内置示例使用手绘分层 SVG，方便没有模型权重的机器复现。

默认先交一段动作预检。左边看轮廓，右边看同一时刻的关节，两边共用成片的表演曲线。足尖在地面上滑、提灯绕着错误的点打转、角色抬头时脖子断开，都适合在这里修。打开生成的 `binding.html` 拖动支点，导出新绑定即可复看。选择 `--auto` 则直接交片。

## 本地起步

需要 Python 3.10 及以上、带 libx264 的 FFmpeg 和 librsvg。模型运行在独立的 Python 环境中，导入现成 SVG 和渲染样片只需要以下依赖。请在本仓库根目录执行。

```bash
# macOS
brew install python ffmpeg librsvg

# Debian / Ubuntu
sudo apt-get install python3 python3-venv ffmpeg librsvg2-bin
```

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

./scripts/motion doctor
./scripts/motion make --demo --kind animal --job runs/first-look
# 打开 runs/first-look/action-check.mp4
./scripts/motion finish --job runs/first-look --approve
```

用自己的角色图直接出片，第一次会部署模型。建议使用透明 PNG，或纯色背景、四肢分开的单个角色。只有文字时，先由调用此 Skill 的创作 Agent 按设定作一张角色参考图。原始模型的输入是图像。

```bash
./scripts/motion setup-model
./scripts/motion make --image courier.png --kind animal --job runs/my-film --auto
```

手边已有角色 SVG，可以直接导入。人物挥手示例另外给肩、肘、手腕加了角度关键帧。

```bash
./scripts/motion make --svg assets/cast/wayfinder.svg --kind human \
  --take examples/mountain-greeting/take.json --job runs/greeting --auto

./scripts/motion make --demo --kind object --job runs/compass
```

要让支持 Agent Skills 的客户端发现它，将本仓库作为名为 `unlimited-motion` 的技能目录放入客户端的技能搜索路径。Codex 本地目录也可以用符号链接，后续更新同一份仓库即可。

```bash
mkdir -p "${CODEX_HOME:-$HOME/.codex}/skills"
ln -s "$PWD" "${CODEX_HOME:-$HOME/.codex}/skills/unlimited-motion"
```

## 本地推理

| 本机环境 | 后端 | 首次部署 |
| --- | --- | --- |
| Apple Silicon | Xylolabs 移植的 MLX 4-bit 版，权重仓库约 2.72 GB | 使用 Python 3.12 或 3.11，安装 mlx-vlm 0.8.1 |
| x86-64 Linux、支持 BF16 的 NVIDIA GPU | 百度原版 Transformers，权重约 6.67 GB | 使用 Python 3.12，按官方推理示例锁定依赖 |

安装器优先寻找对应的 Python 解释器，缺少时通过 `uv` 准备 3.12。默认按平台选择，也可显式传 `--backend mlx` 或 `--backend cuda`。模型代码和权重固定到指定提交，第一次部署需要访问 Python 包源和 Hugging Face。模型保存在 `.models/`，可用 `UNLIMITED_MOTION_HOME` 指向共享缓存目录。

图像入口会校正 EXIF 方向，保留前景遮罩，准备 2048 × 2048 的输入，再执行本地模型。相同输入和模型修订共用 SVG 缓存。改步幅、灯光触发时刻、相机或分辨率只需要重新渲染。模型版本、角色来源和缓存命中记录在任务的 `state.json` 中。部署依据见[百度模型卡](https://huggingface.co/baidu/Unlimited-SVG)和[社区 MLX 模型卡](https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-4bit)。

## 动作为什么连得起来

**同一只脚有两个坐标。** 髋关节随身体前进，支撑中的脚尖却要短暂停在同一块地砖上。这里用角色走过的距离推进步态相位，再用两节骨骼的逆运动学回求膝盖。镜头慢下来时，脚步也会随位移减慢。步幅超过腿长可达范围时，脚仍会滑；预检里能直接看到这个误差。

**画序也是角色设定的一部分。** 四条腿的远近关系、背包压在哪一层、灯从哪条带子垂下，都存进角色母版。手工分层的部件用刚性父子变换，能保持道具和扣环的形状。面对没有语义标签的模型 SVG，运行时会估算轮廓和足底，给附近骨段分配变形权重。转轴锁不准时，可以明确指定；要让一条被遮住的胳膊大幅挥出，分层补画会比拉伸轮廓自然。

**一次遮挡可以完成一次过场。** 远山、渡槽、路面和近处的旗杆位于不同深度。相机向右走时，旗杆先掠过，山脊只挪了一点。观众凭这种相对速度就能感到自己穿过了山口。预先摆好地标和揭示时机，同一条相机曲线便能从赶路过渡到抵达。相邻节拍共享位置和速度，起跳、收步与停镜各自有连续的轨迹。

## 与 Seedance 类视频生成怎样取舍

| 制作需求 | unlimited-motion | Seedance 类生成视频 |
| --- | --- | --- |
| 一个角色演十种节奏 | 复用同一 SVG 与骨架，新增版本支付本地渲染成本 | 适合由参考素材引导模型重新演绎画面，生成耗时与费用取决于所选服务 |
| 把抬手延后 0.4 秒 | 移动对应的关节关键帧，身体和场景保留原有素材 | 通过提示或参考视频表达修改，交付前需检查实际动作时序 |
| 连续横移并重复经过同一地标 | 共用世界坐标、角色画序和相机，所以容易保持形象与地理连续性 | 可合成更自由的运镜、视角、材质和动态光照 |
| 镜头绕到身后，雨水打湿衣料 | 需要补背面素材、形变或专门效果 | 更适合需要模型补充新视角、自然运动和环境细节的镜头 |

这条路线的成本优势集中在**首张角色图完成后的反复改片**。本次 Apple Silicon 实测，12 秒样片含 288 帧，720p、24 fps，最终一次完整布景和 H.264 导出约 **6.6 秒**；同一段动作预检编码约 **1.6 秒**。两项均为手绘 SVG 路径实测，排除了模型下载和首次矢量化。渲染默认最多使用四个并行工作线程，可用 `UNLIMITED_MOTION_WORKERS=1` 限制内存占用。仓库未做 Seedance 同机或同价位实测。参见 [Seedance 能力说明](https://seed.bytedance.com/en/seedance2_0)。

## 长期维护

| 位置 | 负责的内容 |
| --- | --- |
| [SKILL.md](SKILL.md) | Agent 入口、动作确认和一次到底的交付约定 |
| [格式说明](docs/format.md) | 角色坐标、绑定模式、场景图层、动作曲线和自定义表演 |
| [examples](examples) | 可改写的镜头谱，含狐狸信使和山口行礼 |
| [assets](assets) | 三类演员的分层母版、可替换的场景、离线绑定编辑器 |
| [unlimited_motion](unlimited_motion) | 模型适配、轮廓绑定、骨骼、镜头采样、渲染和任务状态 |
| [tests](tests) | 接触点、镜头连续性、无标签 SVG、预检失效、模型适配契约和 MP4 冒烟测试 |

运行 `python3 -m unittest discover -s tests -v`。GitHub Actions 在 Linux 上运行无需下载权重的测试。更换模型后，还需在目标设备上用真实参考图跑一次 `make --image`，查看轮廓、遮罩和关节在大幅动作时是否对齐。本次开发环境无法访问模型下载源，首次真实权重推理尚待验证。

代码、原创示例和素材使用 [MIT 许可证](LICENSE)。上游模型和推理环境按各自仓库的许可单独下载。
