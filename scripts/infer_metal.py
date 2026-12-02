"""One local model invocation, using the isolated, hash-locked MLX environment."""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from unlimited_svg_mlx import UnlimitedSVG


def main():
    weights, image, output, metrics = map(Path, sys.argv[1:])
    if not mx.metal.is_available():
        raise RuntimeError("MLX cannot access a Metal GPU")
    mx.set_default_device(mx.gpu)
    start = time.perf_counter()
    model = UnlimitedSVG(model_dir=weights, precision="bf16", archive_dir=output.parent)
    loaded = time.perf_counter()
    svg = model.generate(image, temperature=0.0)
    finished = time.perf_counter()
    output.write_text(svg, encoding="utf-8")
    metrics.write_text(json.dumps({
        "device": "metal-gpu", "load_seconds": round(loaded - start, 3),
        "generation_seconds": round(finished - loaded, 3),
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
