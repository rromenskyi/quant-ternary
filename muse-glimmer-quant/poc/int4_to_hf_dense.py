"""Write a dense bf16 Hugging Face checkpoint of Muse Glimmer 1.5 INT4: every
fractional_q4 module dequantized with Meta's formula (the trained bf16 values),
norms as shipped, and a vision tower for llama.cpp's mmproj converter:

  --vision bf16   the BF16 repo's tower (unquantized), with the adapter and
                  vision_projection from the INT4 repo (trained with the INT4
                  language model);
  --vision meta   Meta's PTQ tower dequantized (INT4 affine / INT8 symmetric).

This is the reference for KL divergence in llama.cpp and the source for the
smaller GGUF builds.

    python int4_to_hf_dense.py --int4 m/int4 --bf16 m/bf16 --out m/int4-dense
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


class Reader:
    def __init__(self, root: Path):
        self.root = root
        self.where = json.load(open(root / "model.safetensors.index.json"))["weight_map"]
        self.files = {}

    def get(self, name):
        shard = self.where[name]
        if shard not in self.files:
            self.files[shard] = safe_open(self.root / shard, "pt")
        return self.files[shard].get_tensor(name)


def unpack(p):
    n, k2 = p.shape
    return torch.stack([p & 15, p >> 4], -1).reshape(n, k2 * 2).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--int4", required=True)
    ap.add_argument("--bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vision", default="bf16", choices=["bf16", "meta"])
    args = ap.parse_args()
    src, out = Path(args.int4), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r = Reader(src)
    keys = list(r.where)
    tensors = {}
    for k in keys:
        if k.endswith(".weight_packed"):
            p = k[: -len(".weight_packed")]
            q = unpack(r.get(k))
            n = q.shape[0]
            if (p + ".weight_offset") in r.where:  # fractional_q4, gs 256
                s, o = r.get(p + ".weight_scale").float(), r.get(p + ".weight_offset").float()
                w = (q.view(n, -1, 256) + o[..., None]) * s[..., None]
            else:  # vision int4 affine, gs 32
                s, m = r.get(p + ".weight_scale").float(), r.get(p + ".weight_min").float()
                w = q.view(n, -1, 32) * s[..., None] + m[..., None]
            tensors[p + ".weight"] = w.view(n, -1).to(torch.bfloat16)
        elif k.endswith((".weight_scale", ".weight_offset", ".weight_min")):
            continue
        elif k.startswith("model.vision_tower.") and k.endswith(".weight") and (k[: -len(".weight")] + ".weight_scale") in r.where:
            p = k[: -len(".weight")]
            q = r.get(k).float()
            n = q.shape[0]
            s = r.get(p + ".weight_scale").float()
            tensors[k] = (q.view(n, -1, 32) * s[..., None]).view(n, -1).to(torch.bfloat16)
        else:
            tensors[k] = r.get(k)
    if args.vision == "bf16":
        rb = Reader(Path(args.bf16))
        tower = [k for k in rb.where if k.startswith("model.vision_tower.")]
        for k in [k for k in tensors if k.startswith("model.vision_tower.")]:
            del tensors[k]
        for k in tower:
            tensors[k] = rb.get(k)
    # shards of ~5 GB
    shards, cur, size, wmap = [], {}, 0, {}
    for k in sorted(tensors):
        cur[k] = tensors[k].contiguous()
        size += cur[k].numel() * cur[k].element_size()
        if size > 5e9:
            shards.append(cur)
            cur, size = {}, 0
    if cur:
        shards.append(cur)
    total = 0
    for i, sh in enumerate(shards):
        name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, str(out / name), metadata={"format": "pt"})
        for k, v in sh.items():
            wmap[k] = name
            total += v.numel() * v.element_size()
    json.dump({"metadata": {"total_size": total}, "weight_map": wmap}, open(out / "model.safetensors.index.json", "w"), indent=2)
    config = json.load(open(src / "config.json"))
    config.pop("quantization_config", None)
    json.dump(config, open(out / "config.json", "w"), indent=2)
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copyfile(f, out / f.name)
    print(f"wrote {out}: {total / 1e9:.2f} GB, vision {args.vision}")


if __name__ == "__main__":
    main()
