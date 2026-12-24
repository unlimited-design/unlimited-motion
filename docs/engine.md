# Motion 引擎与接口 v1

多镜头 SVG 讲解员使用 `motion.speaker_rig.portrait_timeline_drive(wav_path, shots, duration, fps=...)`。传入合成后的单声道 16 位 PCM WAV、总秒数、实际帧率和按时间排序的镜头列表。每镜包含全片起点 `start_s`、时长 `duration` 和本镜相对时间 `words[].start/end`。函数按全片时钟采样，返回逐帧的 `open`、`round` 和 `accent`，不加剪纸开场等待。配音和时间轴不匹配会报错。运行 `python -m pytest -q tests/test_portrait_speech.py` 核对停顿、跨镜及帧率。

`unlimited_motion/` 保留原 Skill、CLI、工程状态机和格式校验。扩展包 `motion/` 复用这些基础能力，提供分层和骨骼运动、半身表演、局部形变、图层处理、接触与姿态分析、预设、合成和音效。`runtime/js/` 提供动作求解与检查。调用方负责模型选择、服务授权和任务管理。

`motion/interface.json` 声明接口版本及 `make`、`check`、`finish`。推荐调用方设置 `MOTION_PYTHON`，指向已安装依赖的解释器。使用 `--approve` 前确认本次预览。校验会检查画稿、骨骼、动作和场景输入的指纹。画幅支持 16:9、9:16、3:4 和 1:1，见[格式规范](format.md)。

集成方应记录验证通过的完整 Git 提交 SHA，用 `git rev-parse HEAD` 核对。接口 v1 约定 `rig.json`、`take.json`、`state.json` 和 `runtime/js/`。仅在保持这些约定的前提下扩展 v1。更改命令、文件格式或运行时位置时，需要同时更新接口声明、测试和调用方。

原 CLI 沿用 `requirements.txt`。验证扩展引擎时使用独立的 Python 3.12 环境，准备 Node.js 24、FFmpeg 和 FFprobe。系统没有 librsvg 时可使用依赖中提供的 resvg-py。模型权重另行准备。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q tests
node --test tests/js/*.test.mjs
```

Apple Silicon 的可选 Q8 转换用 `python -m motion.metal` 安装。安装器核对 `runtime/metal/q8.sha256` 并隔离运行环境。默认位置为本仓 `.models/unlimited-svg-q8`，也可提前设置绝对路径 `UNLIMITED_SVG_Q8_DIR`。姿态分析使用本机 RTMLib 缓存，Linux 隔离运行环境见 `requirements-rig-linux.lock`。分发时请检查[第三方组件](../THIRD_PARTY_NOTICES.md)。

## SVG 人像语音驱动

`motion.speaker_rig.portrait_speech_drive(wav_path, words, duration, fps=30)` 接收单声道 16 位 PCM WAV、分词时间轴和影片总秒数。`words` 中每项的 `start`、`end` 以秒为单位，和 WAV 使用同一零点。若在片头加静音，应同步平移词时间戳。帧数为 `round(duration * fps)`，音频不得超出影片长度。

每帧包含 0 到 1 的 `open`（张口幅度）、`round`（收圆程度）与 `accent`（眉部重音）。调用方直接用这三个数值驱动角色的矢量路径。停顿时嘴唇闭合。收圆程度根据频谱估计，无法精确区分音素。空时间轴、无声或不匹配的输入会报错。引擎在本机计算，配音服务与授权由调用方管理。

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

确认能播放三个目录下的 `film.mp4`，人物预检应额外生成 `action-check.mp4` 和 `binding.html`。这些命令使用已有 SVG，不会安装模型。原版 Metal BF16、CUDA 与扩展模块 MLX Q8 的推理需要分别在支持的设备上验证。命令行用法见 [README](../README.md)。
