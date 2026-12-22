"""Check only the credentials used by a task. Never return a credential to the browser."""
import os
import re

from motion.astra_route import KEY_ENV

CLOUD_FIELDS = (KEY_ENV, "OPENAI_API_KEY", "MINIMAX_API_KEY", "QIANFAN_API_KEY")


def configured(name):
    value = os.getenv(name, "").strip()
    return bool(re.fullmatch(r'[!-~]+', value) and '"' not in value and "\\" not in value
                and not value.lower().startswith(("your_", "your-", "replace_me", "sk-...")))


def configuration_errors(keys):
    names = dict.fromkeys(name for name in keys if name)
    return [f"请在项目根目录的 .env 中配置有效的 {name}，然后重启工作台。"
            for name in names if not configured(name)]
