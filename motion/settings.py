"""Minimal child environment for local rendering. No model credentials."""
import os


def render_env():
    """Do not forward inference credentials to JavaScript or media subprocesses."""
    allowed = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "HOME", "TMPDIR", "TEMP", "TMP",
               "SystemRoot", "WINDIR", "OPEN_MOTION_CHROME", "OM_FRAME_WORKERS",
               "OM_RENDER_JOBS", "UNLIMITED_MOTION_WORKERS")
    return {name: os.environ[name] for name in allowed if name in os.environ}
