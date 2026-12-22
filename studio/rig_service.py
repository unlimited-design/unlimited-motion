"""Keep the optional Linux ONNX/NumPy stack separate from Studio's interpreter."""
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


class RigUnavailable(RuntimeError):
    """A service configuration error, safe to display to the caller."""


def _analyze(raw, home=None):
    try:
        from . import auto_rig
        if home:
            # Only the isolated worker uses the server-specific weight directory.
            auto_rig.CACHE = home / "weights"
        if not shutil.which("ffmpeg"):
            raise RigUnavailable("自动骨骼服务缺少 FFmpeg，请联系管理员")
        return auto_rig.analyze_upload(raw)
    except ImportError as exc:
        raise RigUnavailable("自动骨骼推理依赖未就绪，请检查 OpenCV、RTMLib 和 ONNX Runtime") from exc
    except FileNotFoundError as exc:
        raise RigUnavailable("自动骨骼模型文件不完整，请联系管理员检查模型目录") from exc


def analyze_upload(raw):
    """Use the current interpreter or a configured local ONNX runtime."""
    configured = os.environ.get("MOTION_RIG_RUNTIME")
    if not configured:
        return _analyze(raw)
    home = Path(configured).resolve()
    if not all((home / folder).is_dir() for folder in ("runtime", "weights")):
        raise RigUnavailable("自动骨骼运行目录未就绪，请联系管理员")

    # No cloud credentials, uploads on disk, or changes to the server's sys.path.
    env = {key: os.environ[key] for key in ("PATH", "HOME", "LD_LIBRARY_PATH", "LANG")
           if key in os.environ}
    env.update(PYTHONPATH=str(home / "runtime"), PYTHONNOUSERSITE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "studio.rig_service", str(home)],
            cwd=Path(__file__).resolve().parents[1], env=env, input=raw,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=True,
        )
        reply = json.loads(proc.stdout)
    except subprocess.TimeoutExpired as exc:
        raise RigUnavailable("自动骨骼处理超时，请稍后再试") from exc
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise RigUnavailable("自动骨骼推理进程异常，请联系管理员检查运行环境") from exc
    if "unavailable" in reply:
        raise RigUnavailable(reply["unavailable"])
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["result"]


def analyze_api(raw, provider_id, consent):
    from . import rig_api
    from .cloud_config import configuration_errors

    provider = rig_api.PROVIDERS.get(provider_id)
    if not consent or provider is None:
        raise ValueError("请选择支持的姿态服务并授权发送此图")
    errors = configuration_errors([provider.key])
    if errors:
        raise RigUnavailable(errors[0])
    from . import auto_rig
    key = os.environ[provider.key].strip()

    def estimate(png):
        return rig_api.request_pose(provider, key, png)
    return auto_rig.analyze_upload(raw, estimate=estimate)


if __name__ == "__main__":
    try:
        # RTMLib prints model loading messages on stdout. Keep the JSON channel clean.
        with contextlib.redirect_stdout(sys.stderr):
            result = _analyze(sys.stdin.buffer.read(), Path(sys.argv[1]))
        response = {"result": result}
    except RigUnavailable as exc:
        response = {"unavailable": str(exc)}
    except (ValueError, OSError) as exc:
        response = {"error": str(exc)}
    json.dump(response, sys.stdout)
