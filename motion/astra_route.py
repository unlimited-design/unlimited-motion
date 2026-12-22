"""Use explicit OpenRouter model IDs, without provider-specific proxies."""
import json
import subprocess

PROVIDER = VISION_PROVIDER = "OpenRouter"
KEY_ENV = VISION_KEY_ENV = "OPENROUTER_API_KEY"
ENDPOINT = VISION_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-6.3-astra"
VISION_MODEL = "deepseek/deepseek-v4.1-flash"


def post_studio_json(body, token, timeout):
    if not token or any(ord(c)<33 or ord(c)>126 or c in ('"', chr(92)) for c in token):
        raise RuntimeError("Invalid OpenRouter credential")
    payload = json.loads(body)
    payload["provider"] = {"allow_fallbacks": False}
    body = json.dumps(payload, ensure_ascii=False)
    cfg = 'header = "Authorization: Bearer ' + token + '"\n'
    cfg += "data-binary = " + json.dumps(body, ensure_ascii=False) + "\n"
    from .settings import render_env
    result = subprocess.run(
        ["curl", "-q", "-sS", "--fail", "--connect-timeout", "8", "--max-time", str(timeout),
         "--config", "-", "-H", "Content-Type: application/json", ENDPOINT],
        env=render_env(), input=cfg, text=True, capture_output=True, timeout=timeout + 5,
    )
    if result.returncode:
        raise RuntimeError(f"{PROVIDER} request failed ({result.returncode}). No fallback.")
    return json.loads(result.stdout)
