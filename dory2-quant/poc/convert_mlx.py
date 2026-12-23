"""Dory 2.0 -> MLX with GPTQ codes (gptq_dory2.py), or plain MLX rounding without --gptq.

Embedding and head: MLX rounding at --embed-bits/--head-bits. The loop conditioning, the state
update and the delta rule's a/b projections stay BF16 (the model's own quant_predicate).

    python convert_mlx.py --hf DIR --out DIR --recipe attn=8,gdp=6,mlp=4 [--gptq FILE]
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.convert import convert


def pack(codes, bits):
    """uint8 codes [rows, n] -> MLX's packed uint32 [rows, n * bits / 32] (little-endian bit stream)."""
    b = np.unpackbits(codes[..., None], axis=-1, bitorder="little")[..., :bits]
    return np.packbits(b.reshape(codes.shape[0], -1), axis=-1, bitorder="little").view("<u4")


def main():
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
    kinds = {"linear_attention": "gdp", "full_attention": "attn", "mlp": "mlp"}
    types = json.loads((Path(a.hf) / "config.json").read_text())["layer_types"]

    def predicate(path, module):
        if path.endswith("embed_tokens"):
            return {"group_size": a.group_size, "bits": a.embed_bits}
        if path.endswith("lm_head"):
            return {"group_size": a.group_size, "bits": a.head_bits}
        if ".mixer." in path and not path.endswith(("a_proj", "b_proj")):
            return {"group_size": a.group_size, "bits": bits[kinds[types[int(path.split(".")[2])]]]}
        return False

    convert(a.hf, a.out, quantize=True, q_group_size=a.group_size, q_bits=min(bits.values()), quant_predicate=predicate)
    if a.gptq:
        g, meta = mx.load(a.gptq, return_metadata=True)
        assert json.loads(meta["recipe"]) == bits and int(meta["group_size"]) == a.group_size, meta
        left = {k.rsplit(".", 1)[0] for k in g}
        for f in sorted(Path(a.out).glob("model*.safetensors")):
            t = mx.load(str(f))
            mx.eval(t)
            for name in sorted(n for n in left if f"{n}.weight" in t):
                b = bits[kinds[types[int(name.split(".")[2])]]]
                new = {"weight": mx.array(pack(np.array(g[f"{name}.codes"]), b)),
                       "scales": g[f"{name}.scales"], "biases": g[f"{name}.biases"]}
                for k, v in new.items():
                    old = t[f"{name}.{k}"]
                    assert (old.shape, old.dtype) == (v.shape, v.dtype), (name, k, old.shape, v.shape, old.dtype, v.dtype)
                    t[f"{name}.{k}"] = v
                left.discard(name)
            mx.save_safetensors(str(f), t, metadata={"format": "mlx"})
        assert not left, f"not in the MLX model: {sorted(left)[:5]}"
    print("CONVERT_DONE")


if __name__ == "__main__":
    main()
