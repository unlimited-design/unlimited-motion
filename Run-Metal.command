#!/bin/sh
set -eu
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")"
root=$(pwd -P)
for tool in ffmpeg rsvg-convert; do
  if ! command -v "$tool" >/dev/null; then
    echo 'Install the render tools with: brew install ffmpeg librsvg' >&2
    exit 1
  fi
done
if [ -n "${UNLIMITED_MOTION_HOME:-}" ]; then
  mkdir -p "$UNLIMITED_MOTION_HOME"
  UNLIMITED_MOTION_HOME=$(cd "$UNLIMITED_MOTION_HOME" && pwd -P)
else
  UNLIMITED_MOTION_HOME="$root/.models"
fi
export UNLIMITED_MOTION_HOME
./scripts/motion setup-model --backend metal
export MOTION_PYTHON="$UNLIMITED_MOTION_HOME/metal/venv/bin/python"
mkdir -p runs
job="runs/metal-buoy-$(date +%Y%m%d-%H%M%S)-$$"
./scripts/motion make --backend metal --fresh --image examples/metal-buoy/buoy.png \
  --kind object --take examples/metal-buoy/take.json --job "$job" --auto
"$MOTION_PYTHON" - "$job" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
job = Path(sys.argv[1]).resolve()
actor = json.loads((job / "state.json").read_text())["actor"]
assert actor["source"] == "model" and actor["cache_hit"] is False
assert actor["device"] == "metal-gpu" and actor["precision"] == "bf16"
assert actor["svg_sha256"] == hashlib.sha256((job / "actor.svg").read_bytes()).hexdigest()
print(f"Fresh Metal generation: {actor['generation_seconds']:.2f} s")
print(f"SVG: {job / 'actor.svg'}\nFilm: {job / 'film.mp4'}\nRecord: {job / 'state.json'}")
PY
