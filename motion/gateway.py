"""Image generation for Studio illustrations."""
import base64
import io
from urllib.parse import urlsplit
import os
from pathlib import Path

import requests
from PIL import Image, ImageOps

from .astra_route import ENDPOINT
from .io import atomic

SEED = "bytedance-seed/seedream-4.5"


class GatewayError(RuntimeError):
    def __init__(self, message, status=None, error_type=None):
        super().__init__(message)
        self.status = status
        self.error_type = error_type


def inline_image(path):
    with Image.open(path) as img:
        out = io.BytesIO()
        ImageOps.exif_transpose(img).convert("RGBA").save(out, "PNG")
        return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


class CreateGatewayClient:
    """One explicit public model per request. No account discovery or URL forwarding."""
    def __init__(self):
        self._token = os.environ.get("OPENROUTER_API_KEY", "").strip()

    def _completion(self, payload, timeout=150):
        if not self._token:
            raise GatewayError("请在 .env 设置 OPENROUTER_API_KEY")
        model = payload["model"]
        try:
            with requests.post(ENDPOINT, headers={"Authorization": "Bearer "+self._token},
                               json=dict(payload, provider={"allow_fallbacks": False}),
                               timeout=timeout, allow_redirects=False) as response:
                if response.status_code != 200:
                    raise GatewayError(f"OpenRouter HTTP {response.status_code}", response.status_code)
                data = response.json()
            if data.get("model") != model or data["choices"][0].get("finish_reason") != "stop":
                raise GatewayError("模型回执不一致或生成中断")
            return data["choices"][0]["message"], data
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise GatewayError("模型请求失败或回执无效") from None

    def generate_image(self, prompt, *, model="seedream-4.5", aspect_ratio="1:1", reference_urls=None,
                       dest_path=None, timeout_seconds=360):
        if not prompt.strip():
            raise GatewayError("生图提示词不能为空")
        if model not in (SEED, "seedream-4.5"):
            raise GatewayError("仅支持 Seedream 4.5")
        content = [dict(type="text", text=prompt)]
        for url in reference_urls or []:
            public = urlsplit(url) if isinstance(url, str) else None
            if not (public and (url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")) or (
                public.scheme == "https" and public.hostname and not public.username and not public.password
            ))):
                raise GatewayError("请使用授权公开的 HTTPS 图片或本机上传的 PNG、JPEG")
            content.append(dict(type="image_url", image_url=dict(url=url)))
        try:
            msg, data = self._completion(dict(model=SEED, modalities=["image"],
                                              image_config=dict(aspect_ratio=aspect_ratio),
                                              messages=[dict(role="user", content=content)]), timeout_seconds)
            url = msg["images"][0]["image_url"]["url"]
            if not url.startswith("data:image/"):
                raise ValueError
            blob = base64.b64decode(url.split(",",1)[1],validate=True)
            with Image.open(io.BytesIO(blob)) as im:
                if im.width*im.height > 25000000:
                    raise ValueError
                out = io.BytesIO()
                im.convert("RGBA").save(out,"PNG")
                if dest_path:
                    atomic(Path(dest_path),out.getvalue())
                return dict(task_id=data.get("id"), model=data["model"],
                            url="data:image/png;base64,"+base64.b64encode(out.getvalue()).decode(),
                            width=im.width, height=im.height, saved_path=str(dest_path) if dest_path else None)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            raise GatewayError("图像模型未返回有效画稿") from None
