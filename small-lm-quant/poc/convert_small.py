"""Small dense chat model -> MLX with GPTQ codes (gptq_small.py), or plain MLX rounding without --gptq.

    python convert_small.py --hf DIR --out DIR --recipe attn=8,mlp=4 [--gptq FILE] [--embed-bits 8] [--head-bits 8]
"""
import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.convert import convert

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[1] / "dory2-quant" / "poc"):
    sys.path.insert(0, str(p))
from convert_mlx import pack  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hf", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--recipe", required=True)
ap.add_argument("--gptq")
ap.add_argument("--group-size", type=int, default=64)
ap.add_argument("--embed-bits", type=int, default=8)
ap.add_argument("--head-bits", type=int, default=8)
a = ap.parse_args()
bits = {k: int(v) for k, v in (p.split("=") for p in a.recipe.split(","))}


def of(path):
    if path.endswith("lm_head"):
        return a.head_bits
    return a.embed_bits if path.endswith("embed_tokens") else bits["attn" if ".self_attn." in path else "mlp"]


convert(a.hf, a.out, quantize=True, q_group_size=a.group_size, q_bits=min(bits.values()),
        quant_predicate=lambda path, m: {"group_size": a.group_size, "bits": of(path)}, trust_remote_code=False)
for f in Path(a.out).glob("*.py"):  # MLX has its own model code
    f.unlink()
cfg = json.loads((Path(a.out) / "config.json").read_text())
cfg.pop("auto_map", None)  # or Transformers asks to run that code when it loads the tokenizer
(Path(a.out) / "config.json").write_text(json.dumps(cfg, indent=4, ensure_ascii=False) + "\n")
if a.gptq:
    g, meta = mx.load(a.gptq, return_metadata=True)
    assert json.loads(meta["recipe"]) == bits and int(meta["group_size"]) == a.group_size, meta
    left = {k.rsplit(".", 1)[0] for k in g}
    for f in sorted(Path(a.out).glob("model*.safetensors")):
        t = mx.load(str(f))
        mx.eval(t)
        for name in sorted(n for n in left if f"{n}.weight" in t):
            new = {"weight": mx.array(pack(np.array(g[f"{name}.codes"]), of(name))),
                   "scales": g[f"{name}.scales"], "biases": g[f"{name}.biases"]}
            for k, v in new.items():
                old = t[f"{name}.{k}"]
                assert (old.shape, old.dtype) == (v.shape, v.dtype), (name, k, old.shape, v.shape, old.dtype, v.dtype)
                t[f"{name}.{k}"] = v
            left.discard(name)
        mx.save_safetensors(str(f), t, metadata={"format": "mlx"})
    assert not left, f"not in the MLX model: {sorted(left)[:5]}"
print("CONVERT_DONE")
