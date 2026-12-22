"""One service inventory for the form, job creation and retry. No outbound requests."""
from __future__ import annotations

from dataclasses import dataclass

from motion.astra_route import KEY_ENV
from .cloud_config import configuration_errors
from .tts import system_voice

STRATEGIES = {"auto", "original", "auto_stride", "diagram", "cutout", "stylized_rig",
              "illustrate", "illustrate_svg", "unlimited_svg", "photo_multi_object",
              "storybook_layered", "layered_rig"}


@dataclass(frozen=True)
class Choices:
    provider: str
    image_mode: str
    tts: str
    has_image: bool
    audit: bool
    topic: str

    @classmethod
    def parse(cls, data, has_image):
        provider = data.get("provider", "openrouter")
        mode = data.get("image_mode") or "auto"
        if provider != "openrouter":
            raise ValueError("常规生成仅支持 OpenRouter 云端 API，旧版任务请重新创建并授权")
        tts = data.get("tts") or "minimax"
        if tts not in ("system", "minimax", "edge"):
            raise ValueError("未知配音引擎")
        if not isinstance(mode, str) or mode not in STRATEGIES:
            raise ValueError("未知带图策略")
        if not has_image and mode not in ("auto", "original"):
            raise ValueError("示意图分层需要一张平面示意图" if mode == "diagram" else "所选带图策略需要参考图片")
        audit = bool(data.get("l3_audit"))
        if audit and has_image and mode in ("original", "auto_stride"):
            raise ValueError("此渲染路径不支持 L3 代码返修，请取消勾选")
        return cls(provider, mode, tts, has_image, audit, str(data.get("topic") or ""))

    @classmethod
    def for_edit(cls, body):
        return cls("openrouter", "edit", "", False, bool(body.get("l3_audit")), "")

    def services(self):
        entries = []

        def add(scope, name, data, key=KEY_ENV, image=False):
            entries.append(dict(id=scope, name=name, data=data, key=key, image=image))

        mode = self.image_mode
        if mode == "edit":
            add("edit", "OpenRouter · 单镜精修", "原有分镜、镜头代码和精修意见")
        else:
            desc = "主题、分镜和镜头描述"
            if self.has_image:
                desc += "、色块和布局摘要" if mode == "diagram" else "、素材特征或矢量信息"
            add("director", "OpenRouter · GPT 编导", desc)
            if self.has_image and mode in ("auto", "original", "auto_stride", "layered_rig",
                                           "photo_multi_object", "storybook_layered"):
                add("vision", "OpenRouter · 看图", "参考图缩略图和主题，供识图、场景或角色分析", image=True)
        if self.has_image:
            from .pipeline import _ILLUSTRATE_STYLE_RE
            may_draw = mode == "auto" and _ILLUSTRATE_STYLE_RE.search(self.topic)
            if mode in ("illustrate", "illustrate_svg") or may_draw:
                add("illustration", "OpenRouter · GPT 与 Seedream 插画",
                    "参考图片和主题，用于生成插画，再在本机去背", image=True)
            if mode in ("illustrate_svg", "unlimited_svg"):
                add("vector", "千帆 · Unlimited-SVG", "去背后的插画" if mode == "illustrate_svg" else "参考图片",
                    "QIANFAN_API_KEY", True)
        if self.tts == "minimax":
            add("minimax", "MiniMax · 语音合成", "仅发送旁白文本及语音参数", "MINIMAX_API_KEY")
        if self.tts == "edge":
            add("edge", "Microsoft Edge-TTS · 在线配音", "仅发送旁白文本及语音参数，无需 API Key", None)
        if self.audit:
            add("audit", "OpenRouter · DeepSeek 视觉审片", "符合审片条件的渲染抽帧和镜头说明", image=True)
        return entries

    def preflight(self):
        services = self.services()
        errors = configuration_errors(s["key"] for s in services)
        if self.tts == "system":
            try:
                system_voice()
            except (ValueError, RuntimeError) as exc:
                errors.append(str(exc))
        return {"services": services, "errors": errors}

    def authorize(self, body):
        result = self.preflight()
        scopes = result["services"]
        required = [s["id"] for s in scopes]
        approved = body.get("approved_services", [])
        if required and (not isinstance(approved, list) or not all(s in approved for s in required)
                         or body.get("cloud_consent") is not True):
            raise ValueError("请逐项确认云端服务 (cloud_consent=true / approved_services)：" +
                             "、".join(s["name"] for s in scopes))
        if result["errors"]:
            raise ValueError("；".join(result["errors"]))
        image_consent = self.has_image and self.image_mode != "diagram"
        return required, image_consent
