"""Package the runnable Studio application without local data or credentials."""
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "LICENSE", "THIRD_PARTY_NOTICES.md", "STUDIO.md", ".env.example", "requirements-cli.txt", "requirements.txt", "requirements-rig-linux.lock",
    "docs/models.md", "scripts/motion", "scripts/remove_background.swift",
    "scripts/infer_metal_q8.py", "runtime/metal/upstream-LICENSE.txt", "runtime/metal/q8.sha256",
    "runtime/metal/pip.lock", "runtime/metal/requirements.lock", "runtime/metal/wheels.html",
    "studio/*.py", "studio/static/index.html", "runtime/js/*.mjs",
    "motion/*.py", "assets/world/*.svg",
    "motion/cli/*.py", "assets/editor.html", "SKILL.md", "docs/format.md", "examples/last-light/take.json",
)


def build(target):
    files = []
    for pattern in SOURCES:
        matched = sorted(ROOT.glob(pattern))
        if not matched:
            raise FileNotFoundError(pattern)
        for path in matched:
            if not path.is_file() or path.resolve() != path:
                raise ValueError(path)
            files.append(path)
    with tarfile.open(target, "x:gz", compresslevel=2) as archive:
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            entry = tarfile.TarInfo("README.md" if name == "STUDIO.md" else name)
            entry.size = path.stat().st_size
            entry.mode = 0o755 if name == "scripts/motion" else 0o644
            with path.open("rb") as source:
                archive.addfile(entry, source)


if __name__ == "__main__":
    build(sys.argv[1])
