# Sweet Dreams · 插袋人像

![输入人像](input.png)

原图里，男孩的手一直插在口袋里，镜头只拍到大腿。这个 5 秒镜头保留了这个姿势。人物先向一侧歪头，停半拍，再回正；肩膀和前臂略微跟随。镜头缓慢推近，最后留在眼镜、脸和 T 恤图案上。输出为 3:4、720 × 960、24 fps。

| 制作环节 | 文件和做法 |
| --- | --- |
| 原始素材 | [原图](input.png)为用户提供的 886 × 1182 PNG。灰色背景有实色像素，原始透明通道只裁掉底边。 |
| 准备模型输入 | [人物 PNG](subject.png)保留发梢、镜框和插袋的双手。用手工粗轮廓引导 GrabCut 细化边缘，裁成透明底。模型入口将它等比补成 2048 × 2048。 |
| 人物绑定 | [rig.json](rig.json) 定义 10 根骨骼，颈部控制头和两侧镜框，躯干带动肩、肘和前臂。胯部的两个支点稳定裤腿的裁切边缘。 |
| 导演动作 | [take.json](take.json) 写明颈部转角、身体倾斜和前臂补偿的关键帧；[studio.svg](studio.svg) 是独立背景。 |
| 本地模型复现 | 在 Apple Silicon Mac 上双击 [Run-Portrait.command](Run-Portrait.command)。它对这张人物 PNG 强制执行一次百度 Unlimited-SVG BF16 推理，输出新的任务目录。 |

## 检查本地模型的结果

安装和推理的终端日志保存在仓库根目录的 `runs/sweet-dreams-metal-*.log`。脚本在本目录创建带时间戳的任务。打开其中的 `reference.png` 可看送给模型的像素。生成的 `actor.svg`、透明遮罩 `matte.png`、`rig.json`、`binding.html`、`action-check.mp4` 和 `film.mp4` 都位于同一目录。验证脚本会核对人物输入和 SVG 的 SHA-256，并检查 `state.json` 的模型来源、GPU 和缓存命中情况。

## 几何矢量对照

用同一张人物 PNG 的轮廓和彩色三角网生成了第二份 [SVG](contours.svg)。放大可以看到网格。该 SVG 只含矢量路径，使用同一份骨架和镜头导出[对照成片](contour-preview.mp4)和[骨骼预检](contour-joints.mp4)。[生成记录](contour-record.json)列有输入和交付文件的 SHA-256，并标明 `model_inference: false`。

从仓库根目录复现对照版：

```sh
python3 examples/sweet-dreams/prepare_art.py --contours
./scripts/motion make --kind human --svg examples/sweet-dreams/contours.svg \
  --take examples/sweet-dreams/take.json --rig examples/sweet-dreams/rig.json \
  --job runs/sweet-dreams-contours --auto
./scripts/motion check --job runs/sweet-dreams-contours
```

重新抠图和制作几何对照需要 OpenCV、NumPy、Pillow。本次使用 OpenCV 5.0.0；人物 PNG 已随示例提供，可直接运行模型。
