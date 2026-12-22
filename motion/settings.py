"""Server-side model credentials. Keep server keys out of HTTP responses."""
import os
import re

from motion.io import ROOT

MODEL_KEYS = (
    "QWEN_VL_DIR", "SYSTEM_VOICE", "UNLIMITED_SVG_Q8_DIR",
    "OPENROUTER_API_KEY", "OPENAI_API_KEY",
    "MINIMAX_API_KEY", "QIANFAN_API_KEY",
)


class ModelKeys:
    """Read only allowlisted values. Do not log secrets."""

    def __init__(self):
        path = ROOT / ".env"
        values = {}
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except FileNotFoundError:
            lines = []
        for number, line in enumerate(lines, 1):
            name, separator, raw = line.strip().removeprefix("export ").partition("=")
            name = name.strip()
            if name not in MODEL_KEYS or name in os.environ:
                continue
            # Single-line values only. No interpolation, command evaluation or escapes.
            if raw.startswith((" ", "\t")) and raw.lstrip().startswith("#"):
                raw = ""
            match = re.fullmatch(r"""(?:"([^"]*)"|'([^']*)'|([^\s"']*))(?:\s+#.*)?""", raw.strip())
            if not separator or not match:
                raise ValueError(f".env 第 {number} 行格式有误，请检查 {name} 的引号或空格")
            values[name] = next(value for value in match.groups() if value is not None)
        self._values = {name: os.environ.get(name, values.get(name, "")).strip()
                        for name in MODEL_KEYS}

    def get(self, name):
        return self._values.get(name) or None


def load_env():
    keys = ModelKeys()
    for name in MODEL_KEYS:
        value = keys.get(name)
        if value:
            os.environ.setdefault(name, value)


def render_env():
    """Do not forward inference credentials to JavaScript or media subprocesses."""
    allowed = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "HOME", "TMPDIR", "TEMP", "TMP",
               "SystemRoot", "WINDIR", "OPEN_MOTION_CHROME", "OM_FRAME_WORKERS",
               "OM_RENDER_JOBS", "UNLIMITED_MOTION_WORKERS")
    return {name: os.environ[name] for name in allowed if name in os.environ}
