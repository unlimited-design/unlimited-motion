"""Offline Qwen3-VL runtime for SVG recognition and motion planning. Only the explicit install command downloads files."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time

import requests

from motion.io import ROOT
from motion.settings import ModelKeys

MODEL = "Qwen3VL-4B-Instruct-Q4_K_M"
REPO = "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/1cd86afb9a95c410a6038ab3b40d8b578c892266"
FILES = {
    MODEL + ".gguf": "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a",
    "mmproj-Qwen3VL-4B-Instruct-F16.gguf": "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331",
}
_LOCK = threading.Lock()


def model_dir():
    path = ModelKeys().get("QWEN_VL_DIR") or ".models/qwen3-vl-4b"
    return ROOT / Path(path).expanduser()


def verify(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != FILES[path.name.removesuffix(".part")]:
        raise ValueError(f"{path.name} 校验失败，请移走损坏的文件后重新下载")


def install():
    folder = model_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = folder / name
        if not dest.is_file():
            part = dest.with_suffix(".gguf.part")
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "-C", "-",
                            "-o", str(part), f"{REPO}/{name}"], check=True)
            verify(part)
            part.replace(dest)
        else:
            verify(dest)
        print(name, "SHA-256 OK")


def prerequisites():
    errors = []
    if not shutil.which("llama-server"):
        errors.append("缺少 llama-server，请安装 llama.cpp")
    if not all((model_dir() / name).is_file() for name in FILES):
        errors.append("缺少本地权重，请执行 python -m studio.local_model")
    return errors


def _request(payload):
    """Start an isolated server per inference, never use a remote URL or proxy."""
    with _LOCK, requests.Session() as client, tempfile.TemporaryFile() as log:
        client.trust_env = False
        weights, projector = (model_dir() / name for name in FILES)
        verify(weights)
        verify(projector)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            url = "http://127.0.0.1:%d" % sock.getsockname()[1]
        token = secrets.token_urlsafe(32)
        client.headers["Authorization"] = "Bearer " + token
        env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG") if k in os.environ}
        env["LLAMA_API_KEY"] = token
        proc = subprocess.Popen([
            "llama-server", "--offline", "--no-webui", "--no-warmup",
            "--host", "127.0.0.1", "--port", url.rsplit(":", 1)[1],
            "-m", str(weights), "--mmproj", str(projector), "--alias", MODEL,
            "-c", "8192", "-np", "1",
        ], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 100
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log.seek(0)
                    detail = log.read().decode(errors="replace").replace(token, "***")
                    raise RuntimeError("llama-server 启动失败 " + detail[-500:])
                try:
                    if client.get(url + "/health", timeout=1, allow_redirects=False).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.25)
            else:
                raise TimeoutError("本机 Qwen3-VL 启动超时")
            reply = client.post(url + "/v1/chat/completions", json=payload,
                                timeout=(3, 360), allow_redirects=False)
            if reply.status_code != 200:
                raise RuntimeError(f"本地模型返回 {reply.status_code}，请检查 llama.cpp 版本和上下文长度")
            return reply.json()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


if __name__ == "__main__":
    install()
