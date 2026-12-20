"""A dense (bf16) Muse Glimmer 1.5 checkpoint with vision -> MLX, round to
nearest: text Linears 4-bit, the output head 6-bit, the embeddings 4-bit,
the vision tower 8-bit (patch embedding, adapter and projection bf16).

    python convert_rtn_vl.py --hf m/unc-dense --out out/unc-mlx
"""
import argparse

import mlx.nn as nn
from mlx_lm.convert import convert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()
    gs = args.group_size

    def predicate(path, module, *_):
        if not hasattr(module, "to_quantized"):
            return False
        if path.startswith("vision_tower"):
            if "patch_embedding" in path:
                return False
            return {"group_size": 64, "bits": 8, "mode": "affine"}
        if path.startswith(("vision_adapter", "vision_projection")):
            return False
        if path == "lm_head":
            return {"group_size": gs, "bits": 6, "mode": "affine"}
        return {"group_size": gs, "bits": 4, "mode": "affine"}

    convert(args.hf, args.out, quantize=True, q_group_size=gs, q_bits=4,
            dtype="bfloat16", quant_predicate=predicate)


if __name__ == "__main__":
    main()
