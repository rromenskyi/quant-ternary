"""Glimmer 1.5 vision checks on an MLX build.

1. Feature cosine vs a reference tower: the BF16 repo's tower, unquantized,
   in float32, with the build's own adapter / projection (Meta trained the
   projection with the INT4 language model). Variants: the build's tower as
   shipped, the BF16 tower RTN 8-bit (gs 32 and 64), and the build's tower with
   the 1.0 position layout (use_ij_pos_encoding off) to show what the flag does.
2. Greedy answers to a question per image (--ask), for the build as is.

    python vis_check.py --mlx out/mlx-bf16s --bf16 m/bf16 --images a.jpg b.png
"""
import argparse
import copy
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from PIL import Image
from safetensors import safe_open

from mlx_lm import load
from mlx_lm.models.muse_glimmer_vision import VisionConfig, VisionModel
from mlx_lm.processors.muse_glimmer import Processor
from mlx_lm.sample_utils import make_sampler


def bf16_tower(bf16_dir: Path, cfg: dict) -> VisionModel:
    idx = json.load(open(bf16_dir / "model.safetensors.index.json"))["weight_map"]
    state = {}
    for k, shard in idx.items():
        if k.startswith("model.vision_tower."):
            with safe_open(bf16_dir / shard, "pt") as f:
                state[k[len("model.vision_tower."):]] = mx.array(f.get_tensor(k).float().numpy())
    tower = VisionModel(VisionConfig.from_dict(cfg))
    tower.load_weights(list(state.items()), strict=True)
    mx.eval(tower.parameters())
    return tower


def features(model, tower, pixels, grid):
    saved = model.vision_tower
    model.vision_tower = tower
    try:
        f = model.image_features(pixels, grid).astype(mx.float32)
        mx.eval(f)
        return f
    finally:
        model.vision_tower = saved


def cos_rows(a, b):
    num = (a * b).sum(-1)
    den = mx.sqrt((a * a).sum(-1) * (b * b).sum(-1)) + 1e-12
    c = num / den
    return float(c.mean()), float(c.min())


def answer(model, tok, proc, image, question, max_tokens=120):
    pixels, grid = proc.preprocess_image(np.asarray(image))
    pixels = mx.array(pixels)
    grid = grid[None]
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, reasoning_effort="low")
    patch = model.args.image_token_id
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else tok._tokenizer.get_vocab()
    start, end = vocab["<|image_start|>"], vocab["<|image_end|>"]
    n = int(grid.prod()) // proc.merge_size**2
    i = ids.index(patch)
    ids = ids[:i] + [start] + [patch] * n + [end] + ids[i + 1:]
    x = mx.array([ids])
    emb = model.embed_with_images(x, pixels, grid)
    cache = model.make_cache()
    logits = model(x, cache=cache, input_embeddings=emb)
    sampler = make_sampler(0.0)
    out = []
    for _ in range(max_tokens):
        t = sampler(logits[:, -1, :])
        tid = int(t.item())
        if tid in tok.eos_token_ids:
            break
        out.append(tid)
        logits = model(mx.array([[tid]]), cache=cache)
    return tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlx", required=True)
    ap.add_argument("--bf16")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--ask", default="Describe this image in detail. If there is any text, transcribe it exactly.")
    ap.add_argument("--no-features", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    model, tok = load(args.mlx)
    cfg = json.load(open(Path(args.mlx) / "config.json"))
    proc = Processor.from_config(json.load(open(Path(args.mlx) / "processor_config.json")))
    res = {}
    ref = None
    if args.bf16 and not args.no_features:
        ref = bf16_tower(Path(args.bf16), cfg["vision_config"])
        variants = {"shipped": model.vision_tower}
        for gs in (32, 64):
            t = bf16_tower(Path(args.bf16), cfg["vision_config"])
            nn.quantize(t, group_size=gs, bits=8,
                        class_predicate=lambda p, m: isinstance(m, nn.Linear) and "patch_embedding" not in p)
            t.set_dtype(mx.bfloat16) if hasattr(t, "set_dtype") else None
            variants[f"bf16-rtn8-gs{gs}"] = t
        xy = copy.copy(model.vision_tower)
        variants["shipped-xy-layout"] = xy
    for path in args.images:
        image = Image.open(path).convert("RGB")
        r = {"size": image.size}
        if ref is not None:
            pixels, grid = proc.preprocess_image(np.asarray(image))
            pixels, grid = mx.array(pixels), grid[None]
            fr = features(model, ref, pixels, grid)
            for name, tower in variants.items():
                pe = tower.patch_embedder
                if name == "shipped-xy-layout":
                    pe.use_ij_pos_encoding = False
                f = features(model, tower, pixels, grid)
                if name == "shipped-xy-layout":
                    pe.use_ij_pos_encoding = True
                r[name] = cos_rows(fr, f)
        r["answer"] = answer(model, tok, proc, image, args.ask)
        res[path] = r
        print(path, json.dumps(r, ensure_ascii=False), flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
