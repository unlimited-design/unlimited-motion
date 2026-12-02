"""Pinned HF model, single 2048px square prepared by the parent process."""
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer


def main(weights, source, target):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    opts = {"low_cpu_mem_usage": True}
    shards = list(weights.glob("model*.safetensors"))
    if len(shards) == 1:
        with safe_open(shards[0], framework="pt", device="cpu") as shard:
            missing_metadata = shard.metadata() is None
        if missing_metadata:
            opts.update(low_cpu_mem_usage=False, state_dict=load_file(shards[0]))
    tokenizer = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
    model = AutoModel.from_pretrained(weights, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager", **opts).eval().cuda()
    generate = model.generate
    def greedy(*args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(max_new_tokens=30000, no_repeat_ngram_size=0, do_sample=False, repetition_penalty=1)
        return generate(*args, **kwargs)
    model.generate = greedy
    with TemporaryDirectory() as tmp, torch.inference_mode():
        raw = model.infer(tokenizer, prompt="<image> SVG:", image_file=str(source),
            output_path=tmp, base_size=2048, image_size=2048, crop_mode=False, eval_mode=True)
    match = re.search(r"<svg\b.*?</svg>", raw or "", re.S)
    if not match:
        raise ValueError("Model returned an incomplete SVG. Simplify the reference and retry.")
    ElementTree.fromstring(match[0])
    target.write_text(match[0], encoding="utf-8")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
