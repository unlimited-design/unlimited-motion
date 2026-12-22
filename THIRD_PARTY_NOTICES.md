# 第三方组件与素材

本项目许可证见 [LICENSE](LICENSE)。以下资源各自保留原有许可。分发源码时不包含推理权重、用户素材、生成记录、第三方虚拟环境和本机凭据。

## 随源码分发

- [Unlimited Motion](https://github.com/unlimited-design/unlimited-motion/tree/1928efdd677dadae49d974e957496e3112d3220d) 使用 MIT 许可。Copyright (c) 2026 unlimited-motion contributors。保留原版 Skill、CLI、示例与素材。基础模式通过 `motion/classic.py` 复用 CLI 的轮廓绑定和骨骼求解。工作台和 CLI 共用 `assets/world/` 中的背景。
- [Unlimited-SVG Mac launcher](https://github.com/Ziang-Chen/ultimate-svg-metal/tree/c5c8f43c6b90c243e1279d1fac85f82388234723) 提供 Metal 运行环境锁文件的上游依赖哈希。版权和 MIT 许可全文见 [runtime/metal/upstream-LICENSE.txt](runtime/metal/upstream-LICENSE.txt)。

## 按需安装

| 组件 | 来源与检查位置 |
| --- | --- |
| Unlimited-SVG | [百度原始模型](https://huggingface.co/baidu/Unlimited-SVG)、[MLX Q8](https://huggingface.co/Anionex/Unlimited-SVG-MLX-Q8)、[MLX 4-bit](https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-4bit)。按实际使用的版本核对模型卡和许可。Q8 校验清单包含 LICENSE。 |
| Qwen3-VL | [Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF)。版本和文件摘要在 `studio/local_model.py`。 |
| 姿态与抠图 | [RTMLib](https://github.com/Tau-J/rtmlib)、[rembg](https://github.com/danielgatis/rembg)。请分别核对检测、姿态和抠图模型的权重许可。对未核验的平台框架和外部模型，工作台将抠图许可记录为 unknown。 |
| 运行时 | Python 依赖见 requirements 文件。Node.js、Chromium、FFmpeg、librsvg、llama.cpp 和系统语音由用户环境提供。重新分发运行时或模型前请核对相应版本的许可与归属。 |

上传素材和在线服务的使用范围取决于素材授权及各服务条款。可选服务的数据发送范围见 [模型说明](docs/models.md)。
