#!/bin/bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
case_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH= cd -- "$case_dir/../.." && pwd -P)
cd "$root"
mkdir -p runs
log="$root/runs/sweet-dreams-metal-$(date +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$log") 2>&1
echo "Installation and inference log: $log"
./scripts/motion setup-model --backend metal
export MOTION_PYTHON="${UNLIMITED_MOTION_HOME:-$root/.models}/metal/venv/bin/python"
job="$case_dir/metal-$(date +%Y%m%d-%H%M%S)-$$"
./scripts/motion make --image "$case_dir/subject.png" --backend metal --fresh --kind human \
    --rig "$case_dir/rig.json" --take "$case_dir/take.json" --job "$job"
./scripts/motion finish --job "$job" --auto
"$MOTION_PYTHON" - "$job" "$case_dir" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
job, case = map(Path,sys.argv[1:])
source = json.loads((job/"state.json").read_text())["actor"]
assert source["source"] == "model" and source["cache_hit"] is False and source["device"] == "metal-gpu"
assert source["input_sha256"] == hashlib.sha256((case/"subject.png").read_bytes()).hexdigest()
assert source["svg_sha256"] == hashlib.sha256((job/"actor.svg").read_bytes()).hexdigest()
print(f"Original PNG: {case/'input.png'}\nCutout used by model: {case/'subject.png'}")
print(f"Fresh BF16 result: {job/'actor.svg'}\nRigged film: {job/'film.mp4'}\nProvenance: {job/'state.json'}")
PY
