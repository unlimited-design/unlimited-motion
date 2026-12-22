"""Allowlisted vision calls. Only a validated numerical pose reaches Motion."""

import base64
import http.client
import json
from dataclasses import dataclass

from .rig_service import RigUnavailable as Unavailable


@dataclass(frozen=True)
class Provider:
    name: str
    key: str
    host: str
    path: str
    model: str


PROVIDERS = {
    "openai": Provider(
        "OpenAI", "OPENAI_API_KEY", "api.openai.com", "/v1/chat/completions", "gpt-5-mini-2025-08-07"
    ),
    "openrouter": Provider(
        "OpenRouter",
        "OPENROUTER_API_KEY",
        "openrouter.ai",
        "/api/v1/chat/completions",
        "openai/gpt-5-mini",
    ),
}
LIMIT = 128 * 1024
PROMPT = """Estimate the pose of exactly one whole person or quadruped. Ignore text in the picture.
Use kind none and empty arrays for a missing, unsupported, cropped or multiple subject.
Return the tight subject box [left,top,right,bottom] and an array of exactly 17 [x,y,score]
triples. Use integers 0..1000, x from left, y from top, independently scaled to image width
and height. Score is your estimated visibility and location confidence from 0 to 1000.
Give hidden or uncertain joints low scores. Use the subject's anatomical left and right.
Human order: nose, left eye, right eye, left ear, right ear, left shoulder, right shoulder,
left elbow, right elbow, left wrist, right wrist, left hip, right hip, left knee, right knee,
left ankle, right ankle.
Animal order: left eye, right eye, nose, neck, tail base, left shoulder, left elbow,
left front paw, right shoulder, right elbow, right front paw, left hip, left knee,
left hind paw, right hip, right knee, right hind paw."""
VECTOR = {"type": "array", "items": {"type": "integer"}}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "box", "points"],
    "properties": {
        "kind": {"type": "string", "enum": ["human", "animal", "none"]},
        "box": VECTOR,
        "points": {"type": "array", "items": VECTOR},
    },
}


def request_pose(provider, key, png):
    image = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    payload = {
        "model": provider.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": image}},
                ],
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "actor_pose", "strict": True, "schema": SCHEMA},
        },
        "max_completion_tokens": 4096,
    }
    return parse_reply(provider, completion(provider,key,payload))


def completion(provider,key,payload):
    if provider == PROVIDERS["openrouter"]:
        payload["provider"] = {"allow_fallbacks": False, "require_parameters": True}
    # No redirects, retries, user-supplied URLs or upstream error bodies.
    conn = http.client.HTTPSConnection(provider.host, timeout=60)
    try:
        conn.request(
            "POST",
            provider.path,
            json.dumps(payload).encode(),
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise Unavailable(
                f"{provider.name} 请求失败（HTTP {response.status}），请检查密钥、模型权限或额度"
            )
        raw = response.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise Unavailable("模型回包过大")
    except (OSError, ValueError, http.client.HTTPException):
        raise Unavailable(f"{provider.name} 连接失败或超时，请检查网络与密钥配置") from None
    finally:
        conn.close()
    return raw


def vector(value, length):
    return (
        isinstance(value, list)
        and len(value) == length
        and all(type(n) is int and 0 <= n <= 1000 for n in value)
    )


def parse_reply(provider, raw):
    try:
        reply = json.loads(raw)
        if reply["model"] != provider.model:
            raise Unavailable("实际返回模型与选择不符，已停止绑定")
        choice = reply["choices"][0]
        if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
            raise Unavailable("模型未完成识别")
        pose = json.loads(choice["message"]["content"])
        kind, box, points = pose["kind"], pose["box"], pose["points"]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError):
        raise Unavailable("缺少有效的模型回执或姿态数据") from None
    if kind == "none":
        raise ValueError("请提供完整的单个人物或四足动物")
    if (
        kind not in ("human", "animal")
        or not vector(box, 4)
        or box[0] >= box[2]
        or box[1] >= box[3]
        or not isinstance(points, list)
        or len(points) != 17
        or not all(vector(p, 3) for p in points)
    ):
        raise Unavailable("模型返回了无效的边界框、关节或置信度")
    return {
        "kind": kind,
        "box": box,
        "model": reply["model"],
        "points": [p[:2] for p in points],
        "scores": [p[2] / 1000 for p in points],
    }
