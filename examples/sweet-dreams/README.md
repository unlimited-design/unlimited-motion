# Sweet Dreams · 插袋人像

![初版、快反应、定稿的五秒同步对照](dialogue/comparison.webp)

男孩的双手插在口袋里，原图只拍到大腿。三轮都保留了这个构图，让动作发生在眼镜、肩线与领口之间。三段成片均为 720 × 960、24 fps、5 秒，右侧定稿的最后一秒可以直接取作封面。

| 制作环节 | 可打开的文件 |
| --- | --- |
| 原图和抠像 | [原始 PNG](input.png) 为 886 × 1182。[透明人物 PNG](subject.png) 由手工粗轮廓引导 GrabCut 得到，保留发梢、镜框和插袋的双手。 |
| 矢量母版 | [contours.svg](contours.svg) 用有颜色的三角形拟合人物像素，全部由矢量路径组成。[制作代码](prepare_art.py) · [输入与初版成片的 SHA-256](contour-record.json) |
| 骨骼绑定 | [rig.json](rig.json) 定义 10 根骨骼。眼镜两侧跟随头部，前臂跟随上臂，胯部稳定裤腿边缘。[绑定报告](binding-report.json) 记录了加权网格变形方式。 |
| 手动调整 | 下载仓库后在浏览器打开 [binding.html](binding.html)。选择骨段并拖动支点，或输入归一化坐标，点击「导出 rig.json」。编辑器内嵌了角色图和骨架，可离线使用。 |
| 布景 | 三轮都用同一张 [studio.svg](studio.svg) 作为独立背景。镜头推近与锁定由各轮的动作文件控制。 |

## 三轮导演回看

**第一轮 · 看角色。**「用这张图做五秒，手插着兜，轻轻歪一下头。先给我看看骨架。」初版里，头先往画面左边倾，经过正中后轻轻摆回，镜头缓慢推近。[看片](contour-preview.mp4) · [看骨架](contour-joints.mp4) · [看动作文件](take.json)

**第二轮 · 改反应。**「像是右边有人叫他。往那边反应快一点，停一秒，肩膀晚一点跟。」在 0.55–1.10 秒把头向画面右侧倾到 12°，保持到 2.10 秒。身体从 0.75 秒开始跟随。双手仍在口袋里，眼镜随头部一起倾斜。[看片](dialogue/round-2.mp4) · [看骨架](dialogue/round-2-joints.mp4) · [看动作文件](dialogue/round-2.json)

**第三轮 · 定稿。**「幅度收一半，镜头别推。最后一秒定住，我要拿一帧做封面。」沿用上一轮的动作时机，各骨段转角减半，颈部最大 6°。取消推镜和人物上下浮动，4 秒时头肩回正。封面直接截自定稿的 4.5 秒。[看片](dialogue/round-3.mp4) · [看骨架](dialogue/round-3-joints.mp4) · [看动作文件](dialogue/round-3.json) · [取封面 PNG](dialogue/cover.png)

[初版运行记录](dialogue/round-1-state.json)、[第二版运行记录](dialogue/round-2-state.json)和[定稿运行记录](dialogue/round-3-state.json)均来自本机重演。每轮的 `reviewed_inputs` 与 `film_inputs` 一致，可核对预检和导出时的输入指纹。

## 在本机重演

安装根目录 README 所列依赖后，使用同一 Python 环境在仓库根目录执行下面的命令。脚本读取同一份角色 SVG 和骨架，依次生成每轮的 `action-check.mp4`、`binding.html` 和 `film.mp4`，最后输出并排动图与封面。输出目录使用一个新的名字。

```sh
python3 examples/sweet-dreams/dialogue/replay.py runs/portrait-review
```

要自己导演一版，修改第三轮动作文件的副本，把它放在原文件旁边，以便解析相对路径。下面的命令使用随附骨架。如果已在编辑器中调整骨骼，将 `--rig` 指向自己导出的文件。查看预检后再输出成片。

```sh
case_dir=examples/sweet-dreams
cp "$case_dir/dialogue/round-3.json" "$case_dir/dialogue/my-take.json"
./scripts/motion make --kind human --svg "$case_dir/contours.svg" \
  --rig "$case_dir/rig.json" --take "$case_dir/dialogue/my-take.json" --job runs/my-take
# 在本机打开 runs/my-take/action-check.mp4。
./scripts/motion finish --job runs/my-take --approve
```

如需从 PNG 重建几何母版，安装 OpenCV、NumPy 和 Pillow 后执行 `python3 examples/sweet-dreams/prepare_art.py --contours`。已发布的三轮可以直接使用仓库里的 SVG 重演。

## 用百度 Unlimited-SVG 在 Metal 上推理

三轮影片的矢量母版来自 OpenCV。2026-12-02 的本机模型启动在下载 Python 依赖 `cryptography` 时超时，尚未生成可核验的 BF16 人像 SVG 或成片。

日常使用时把人像交给 Agent 即可。开发者在可访问 Metal 的 Apple Silicon 主机上可单独运行[人像验收脚本](Run-Portrait.command)。它把 [subject.png](subject.png) 等比补成模型输入，加载百度原始 BF16 权重并强制重新推理。终端日志写入仓库根目录的 `runs/sweet-dreams-metal-*.log`。成功后，本目录会出现带时间戳的任务目录，含输入 `reference.png`、模型生成的 `actor.svg`、`matte.png`、骨骼、编辑器、预检和成片。`state.json` 可核对 Metal 设备、缓存命中情况和输入输出 SHA-256。
