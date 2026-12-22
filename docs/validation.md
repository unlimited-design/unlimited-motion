# Skill、CLI 和 Studio 验证

## 原版命令行

在仓库根目录运行下列命令。使用新的任务目录，命令不会覆盖已有工程。

```sh
./scripts/motion install --render-only
./scripts/motion doctor
./scripts/motion make --svg assets/cast/compass.svg --kind object \
  --take examples/metal-buoy/take.json --job runs/compass --auto
./scripts/motion make --svg assets/cast/wayfinder.svg --kind human \
  --take examples/mountain-greeting/take.json --job runs/greeting
./scripts/motion check --job runs/greeting
# 看完动作预检并确认后再运行
./scripts/motion finish --job runs/greeting --approve
./scripts/motion make --svg assets/cast/courier.svg --kind animal \
  --take examples/last-light/take.json --job runs/last-light --auto
```

确认能播放三个目录下的 `film.mp4`，人物预检应额外生成 `action-check.mp4` 和 `binding.html`。这些命令使用已有 SVG，不会安装模型。原版 Metal BF16、CUDA 与工作台 MLX Q8 的推理需要分别在支持的设备上验证。命令行与工作台的入口见 [README](../README.md) 和 [Studio 指南](../STUDIO.md)。

## 工作台验证

在项目根目录激活虚拟环境，准备 Node.js、Chrome 或 Chromium、FFmpeg 和 FFprobe。页面、队列和渲染检查使用本地浏览器。模型测试使用模拟回包。

```sh
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q -ra tests
node --test tests/js/*.test.mjs
node scripts/check_studio_queue.mjs
```

`./scripts/motion studio` 与 `python -m studio.web` 都启动同一个工作台。启动后在另一终端运行 `node scripts/check_local_studio.mjs`，检查桌面和移动端导航及生成模式切换。服务使用自定义端口时，可传入地址，例如 `node scripts/check_local_studio.mjs http://127.0.0.1:8766`。

## 常规生成、图片创意动画与授权

```sh
python -m pytest -q tests/test_cloud_config.py tests/test_generation_options.py tests/test_local_studio.py tests/test_creative.py tests/test_paper_portrait.py
node scripts/check_cloud_config.mjs http://127.0.0.1:8765
```

常规生成测试覆盖 8 种带图策略与 3 种配音的 24 种组合。模拟云端分镜和编码器检查原图运镜、语音分派、时间轴、模型失败和续跑授权。旧版本地任务不可自动改用云端。原图运镜和自动步态可通过 `local-plan.json` 检查云端分镜回执，实际成片信息见 `evidence.json`。

浏览器脚本使用本机工作台，检查常规生成、创意动画、Q 版人像、配音、SVG 和自动骨骼的配置提示。脚本拦截正式提交，仅发送不含图片的预检请求。在没有 `.env` 且未设置 API 密钥的独立源码包上，可以追加 `--empty` 断言未配置状态。切换到全本地 SVG 时不应显示云端配置提示，切换到云端步骤时只列所需的缺失项。测试值可用于验证授权流程，账号权限和成片质量需另行实测。

## 模块与运行路径

| 路径 | 检查重点 |
| --- | --- |
| `studio/web.py` 和 `studio/static/` | 新建生成、队列、成片、单镜精修、自动绑定 |
| `studio/pipeline.py` 和 `runtime/js/` | 分镜、语音、角色、动作、渲染和质检 |
| `studio/svg_task.py` 和 `motion/svg_drivers.py` | SVG 导入、物品分层、图层与骨骼驱动、双路对比 |
| `studio/creative.py` 和 `runtime/js/creative.mjs` | 图片创意动画、离线浏览器执行、Python 动作求解 |
| `studio/rig_service.py` | 默认本机推理、隔离进程和单次授权的 API 识别 |

本机识别需按[模型说明](models.md)安装权重。可在自动骨骼页上传一张有权使用的完整站姿图，选择本机识别，核对关键点、支撑脚和预览视频。工作台沿用 `runs/open_motion/` 的任务路径。提交在线任务前核对模型配置、素材授权与费用。

## 工作台源码包

```sh
mkdir -p dist
python scripts/package_studio.py dist/studio.tar.gz
```

打包命令会拒绝覆盖已有文件。发布包只包含工作台运行依赖的源码、素材、配置样例、安装说明和许可。解压到新的目录后，按 README 启动。验证时检查归档里没有本机密钥、运行目录、模型或缓存。仓库中的测试、持续集成和打包脚本仅用于开发。

## 视觉验收

改动角色动作、画稿、镜头或成片渲染后，重新导出受影响片段，交给独立审片人检查匿名样片。记录文件路径或 SHA-256、帧率、覆盖范围、时间码和结论。步态覆盖完整周期、收步和转身，手势覆盖准备、击点、停留和收回。只看帧序列时，原速自然度与音画同步保留为未判定。

## SVG 动效组合验证

启动工作台后，在项目根目录运行以下检查。浏览器脚本仅调用本机预检，覆盖基础模式 3 种、Agent Skill 3 种、Qwen3-VL 与 GPT 的识别和驱动组合 54 种，共 60 种。不会提交生成任务。

```sh
python -m pytest -q tests/test_svg_basic.py tests/test_svg_local.py tests/test_svg_task.py tests/test_rig_preflight.py tests/test_agent_skill.py tests/test_portrait_motion.py
node scripts/check_svg_choices.mjs http://127.0.0.1:8765
```

基础模式可先用透明背景单主体 SVG 在无密钥、无权重的环境下验证。再用正面动物照片，选择「基础模式」、动物、本地 MLX Q8、自动去背景、「小跳后落地」、9:16、5 秒、柔光棚拍和自然拟音，关闭插画预处理。检查 `binding.json`、`rig.json`、`take.json`、`route.json` 和 `evidence.json`。确认 `route.solver` 为 `classic`，`cloud_services` 为空，全片 150 帧。检查蓄力、离地、收爪、触地和回稳，不应有整幅图同步压扁、接缝断裂或明显脚滑。原速自然度和音画同步需连续播放确认。

本地 AI 复现时，选用一张自行准备的正面动物照片，关闭插画预处理，开启去背景，选择 MLX Q8、本地 Qwen3-VL 图层识别和编排、原生 SVG 图层动效、好奇歪头、竖版 9:16、5 秒、自然拟音和柔光棚拍。检查任务目录的 `vector.json`、`recognition.json`、`route.json`、`motion.json` 与 `evidence.json`。首次转换检查实际 Metal 设备和时间，复用矢量结果时关注 `cache_hit`。逐帧检查头部与耳朵、眼睛和胡须随动，颈部接缝、前爪稳定及收回。云端效果、原速观感和音画同步需要分开验收。

### Agent Skill 验证

`tests/test_agent_skill.py` 固定编排回包，实际执行 `scripts/motion make`、`check` 和 `finish`。覆盖改稿、拒绝旧版本、指纹变更、服务授权和直接出片。测试不要求登录 Codex。

真实联调时使用单主体 SVG，确认云端文字范围，检查队列进入待确认状态。导出一份调过关节的骨架并重新上传。确认旧版可回看，新版的 `state.json` 中 `reviewed_inputs` 与出片后的 `film_inputs` 一致。用分层半身像测试「轻快起跳，头发随动」时，逐帧检查发梢相对头部的滞后、下颌宽度、领口接缝及底部裁切。先确认测试素材可用于该服务，私人参考图和运行证据不要纳入仓库。
