"""Repack Meta's quantization-aware-trained INT4 Muse Glimmer 1.5 checkpoint
(meta-models/Muse-Glimmer-1.5-30B-INT4, `fractional_q4`, group size 256) into
an MLX 4-bit affine checkpoint, with no re-rounding.

The packed codes are reused as is: Meta stores two codes per byte, low nibble
first, which read as little-endian uint32 is exactly MLX's 4-bit packing. Each
gs=256 scale and offset is replicated over the MLX groups (2 x 128 or 4 x 64),
and MLX's bias is offset * scale. The only loss is the storage dtype of the
scales and biases: float32 is exact, float16 / bfloat16 round them
(--scale-dtype; bfloat16 is what stock mlx-lm runs natively).

Vision (--vision):
  meta   Meta's post-training-quantized tower (INT4 affine gs=32 -> MLX 4-bit
         gs=32 exact, INT8 symmetric gs=32 -> MLX 8-bit gs=32 with bias
         -128 * scale), adapter / projection / patch embedder bf16 as shipped.
  bf16   the BF16 repo's tower quantized RTN at --vision-bits, with the
         adapter and vision_projection still taken from the INT4 repo (Meta
         trained the projection with the INT4 language model).
  none   text only.

    python int4_to_mlx.py --int4 <INT4 snapshot> [--bf16 <BF16 snapshot>] \
        --out <dir> [--scale-dtype bfloat16] [--group-size 128] [--vision meta]

The drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) uses the same
packing: --drafter <snapshot> --drafter-out <dir> repacks it into an MLX DFlash
checkpoint for the fork's mlx_lm.models.dflash.
"""
import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open

DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
TEXT_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "LICENSE",
    "USAGE_POLICY.md",
)


class Reader:
    """Lazy tensor access over a sharded safetensors snapshot."""

    def __init__(self, root: Path):
        self.root = root
        index = root / "model.safetensors.index.json"
        if index.exists():
            self.where = json.load(open(index))["weight_map"]
        else:
            with safe_open(root / "model.safetensors", "pt") as f:
                self.where = {k: "model.safetensors" for k in f.keys()}
        self.files = {}

    def keys(self):
        return list(self.where)

    def get(self, name: str) -> torch.Tensor:
        shard = self.where[name]
        if shard not in self.files:
            self.files[shard] = safe_open(self.root / shard, "pt")
        return self.files[shard].get_tensor(name)


def to_mx(t: torch.Tensor, dtype=None) -> mx.array:
    if t.dtype == torch.bfloat16:
        a = mx.array(t.float().numpy()).astype(mx.bfloat16)
    else:
        a = mx.array(t.numpy())
    return a.astype(dtype) if dtype is not None else a


def pack_codes(packed: torch.Tensor) -> mx.array:
    """[N, K/2] uint8, low nibble = even column -> MLX [N, K/8] uint32."""
    p = packed.contiguous().numpy()
    assert p.dtype == np.uint8 and p.shape[1] % 4 == 0, p.shape
    return mx.array(p.view(np.uint32))


def repack_fq4(r: Reader, prefix: str, group_size: int, sdtype) -> dict:
    """fractional_q4 gs=256 module -> MLX weight / scales / biases."""
    scale = r.get(prefix + ".weight_scale").float().numpy()
    offset = r.get(prefix + ".weight_offset").float().numpy()
    rep = 256 // group_size
    # offset * scale of two fp16 numbers is exact in float32.
    bias = (offset * scale).astype(np.float32)
    return {
        "weight": pack_codes(r.get(prefix + ".weight_packed")),
        "scales": mx.array(np.repeat(scale, rep, axis=1)).astype(sdtype),
        "biases": mx.array(np.repeat(bias, rep, axis=1)).astype(sdtype),
    }


def dense_fq4(r: Reader, prefix: str) -> dict:
    """Meta's dequant formula, to the trained bfloat16 values (bit-exact per
    packed_quant_config.json): the reference model for the repack."""
    p = r.get(prefix + ".weight_packed")
    n, k2 = p.shape
    q = torch.stack([p & 15, p >> 4], -1).reshape(n, k2 * 2).float()
    s = r.get(prefix + ".weight_scale").float()
    o = r.get(prefix + ".weight_offset").float()
    w = ((q.view(n, -1, 256) + o[..., None]) * s[..., None]).view(n, -1).to(torch.bfloat16)
    return {"weight": to_mx(w)}


def repack_vision_int4(r: Reader, prefix: str, sdtype) -> dict:
    return {
        "weight": pack_codes(r.get(prefix + ".weight_packed")),
        "scales": to_mx(r.get(prefix + ".weight_scale").float(), sdtype),
        "biases": to_mx(r.get(prefix + ".weight_min").float(), sdtype),
    }


def repack_vision_int8(r: Reader, prefix: str, sdtype) -> dict:
    w = r.get(prefix + ".weight").numpy().astype(np.int16) + 128  # 1..255
    scale = r.get(prefix + ".weight_scale").float().numpy()
    return {
        "weight": mx.array(w.astype(np.uint8).view(np.uint32)),
        "scales": mx.array(scale).astype(sdtype),
        "biases": mx.array(-128.0 * scale).astype(sdtype),
    }


class ShardWriter:
    def __init__(self, out: Path, prefix: str = "model", limit: float = 5e9):
        self.out, self.prefix, self.limit = out, prefix, limit
        self.cur, self.size, self.shards, self.total = {}, 0, [], 0

    def add(self, name: str, a: mx.array):
        mx.eval(a)
        self.cur[name] = a
        self.size += a.nbytes
        self.total += a.nbytes
        if self.size >= self.limit:
            self.flush()

    def add_module(self, name: str, parts: dict):
        for k, v in parts.items():
            self.add(f"{name}.{k}", v)

    def flush(self):
        if not self.cur:
            return
        path = self.out / f"{self.prefix}-tmp-{len(self.shards):05d}.safetensors"
        mx.save_safetensors(str(path), self.cur, metadata={"format": "mlx"})
        self.shards.append((path, list(self.cur)))
        self.cur, self.size = {}, 0

    def finish(self) -> dict:
        self.flush()
        n = len(self.shards)
        weight_map = {}
        for i, (path, names) in enumerate(self.shards):
            final = self.out / f"{self.prefix}-{i + 1:05d}-of-{n:05d}.safetensors"
            path.rename(final)
            weight_map.update({k: final.name for k in names})
        index = {"metadata": {"total_size": self.total}, "weight_map": dict(sorted(weight_map.items()))}
        json.dump(index, open(self.out / f"{self.prefix}.safetensors.index.json", "w"), indent=2)
        return index


def build_target(args):
    int4 = Path(args.int4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sdtype = DTYPES[args.scale_dtype]
    r = Reader(int4)
    config = json.load(open(int4 / "config.json"))
    config.pop("quantization_config", None)
    gs = args.group_size
    quant = {"group_size": gs, "bits": 4, "mode": "affine"}
    w = ShardWriter(out)

    lm = "model.language_model."
    names = r.keys()
    fq4 = sorted({k[: -len(".weight_packed")] for k in names if k.endswith(".weight_packed") and not k.startswith("model.vision_tower.")})
    for prefix in fq4:
        dst = prefix
        if prefix.startswith(lm):
            dst = "model." + prefix[len(lm):]
        w.add_module(dst, dense_fq4(r, prefix) if args.dense else repack_fq4(r, prefix, gs, sdtype))
    print(f"{len(fq4)} fractional_q4 modules " + ("dequantized to bf16" if args.dense else f"repacked (gs=256 -> {gs})"))

    # unquantized language-model tensors (norms)
    for k in names:
        if k.startswith(lm) and not k.split(".")[-1].startswith("weight_"):
            w.add("model." + k[len(lm):], to_mx(r.get(k)))

    if args.vision == "meta":
        vt = "model.vision_tower."
        n4 = n8 = 0
        for k in names:
            if not k.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
                continue
            dst = k[len("model."):]
            if k.endswith(".weight_packed"):
                p = k[: -len(".weight_packed")]
                w.add_module(p[len("model."):], repack_vision_int4(r, p, sdtype))
                quant[p[len("model."):]] = {"group_size": 32, "bits": 4, "mode": "affine"}
                n4 += 1
            elif k.endswith(".weight_scale") and k[: -len("_scale")] in r.where:
                p = k[: -len(".weight_scale")]
                w.add_module(p[len("model."):], repack_vision_int8(r, p, sdtype))
                quant[p[len("model."):]] = {"group_size": 32, "bits": 8, "mode": "affine"}
                n8 += 1
            elif k.endswith((".weight_min", ".weight_scale")):
                continue
            elif k.startswith(vt) and k.endswith(".weight") and (k + "_scale") in r.where:
                continue  # int8 codes, written with their scales above
            else:
                w.add(dst, to_mx(r.get(k)))
        print(f"vision: {n4} int4 + {n8} int8 modules (Meta PTQ), rest bf16")
    elif args.vision == "bf16":
        add_bf16_vision(args, r, w, quant)
    else:
        config.pop("vision_config", None)
        config.pop("image_token_id", None)
        config.pop("video_token_id", None)

    index = w.finish()
    if not args.dense:
        config["quantization"] = quant
        config["quantization_config"] = quant
    config["torch_dtype"] = "bfloat16"
    json.dump(config, open(out / "config.json", "w"), indent=2)
    for f in TEXT_FILES:
        if (int4 / f).exists():
            shutil.copyfile(int4 / f, out / f)
    print(f"wrote {out}: {index['metadata']['total_size'] / 1e9:.2f} GB, scales {args.scale_dtype}")


def add_bf16_vision(args, r_int4: Reader, w: ShardWriter, quant: dict):
    """BF16 repo tower, RTN at --vision-bits; adapter + projection from INT4."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.muse_glimmer_vision import VisionConfig, VisionModel

    rb = Reader(Path(args.bf16))
    cfg = json.load(open(Path(args.int4) / "config.json"))["vision_config"]
    tower = VisionModel(VisionConfig.from_dict(cfg))
    state = {}
    for k in rb.keys():
        if k.startswith("model.vision_tower."):
            state[k[len("model.vision_tower."):]] = to_mx(rb.get(k))
    tower.load_weights(list(state.items()), strict=False)
    missing = {k for k, _ in tree_flatten(tower.parameters())} - set(state)
    assert not missing, f"bf16 vision weights not matched: {sorted(missing)[:5]}"
    nn.quantize(
        tower,
        group_size=args.vision_group_size,
        bits=args.vision_bits,
        class_predicate=lambda p, m: isinstance(m, nn.Linear) and "patch_embedding" not in p,
    )
    for k, v in tree_flatten(tower.parameters()):
        w.add("vision_tower." + k, v)
        if k.endswith(".scales"):
            # mlx-lm reads per-module overrides by exact module path
            quant["vision_tower." + k[: -len(".scales")]] = {
                "group_size": args.vision_group_size, "bits": args.vision_bits, "mode": "affine"}
    for k in r_int4.keys():
        if k.startswith(("model.vision_adapter.", "model.vision_projection.")):
            w.add(k[len("model."):], to_mx(r_int4.get(k)))
    print(f"vision: BF16 tower RTN {args.vision_bits}-bit gs={args.vision_group_size}, adapter/projection from INT4")


def build_drafter(args):
    src, out = Path(args.drafter), Path(args.drafter_out)
    out.mkdir(parents=True, exist_ok=True)
    sdtype = DTYPES[args.scale_dtype]
    r = Reader(src)
    gs = args.group_size
    w = ShardWriter(out, limit=1e12)
    for k in r.keys():
        if k.endswith(".weight_packed"):
            p = k[: -len(".weight_packed")]
            w.add_module(p, repack_fq4(r, p, gs, sdtype))
        elif k.endswith((".weight_scale", ".weight_offset")):
            continue
        else:
            w.add(k, to_mx(r.get(k)))
    index = w.finish()
    shard = next(iter(set(index["weight_map"].values())))
    (out / shard).rename(out / "model.safetensors")
    (out / "model.safetensors.index.json").unlink()
    config = json.load(open(src / "config.json"))
    config.pop("quantization_config", None)
    config["quantization"] = config["quantization_config"] = {"group_size": gs, "bits": 4, "mode": "affine"}
    json.dump(config, open(out / "config.json", "w"), indent=2)
    for f in ("LICENSE", "USAGE_POLICY.md"):
        if (src / f).exists():
            shutil.copyfile(src / f, out / f)
    print(f"wrote drafter {out}: {index['metadata']['total_size'] / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--int4")
    ap.add_argument("--bf16")
    ap.add_argument("--out")
    ap.add_argument("--scale-dtype", default="bfloat16", choices=list(DTYPES))
    ap.add_argument("--group-size", type=int, default=128, choices=[64, 128])
    ap.add_argument("--vision", default="meta", choices=["meta", "bf16", "none"])
    ap.add_argument("--vision-bits", type=int, default=8)
    ap.add_argument("--vision-group-size", type=int, default=32)
    ap.add_argument("--dense", action="store_true", help="dequantize the language model to bf16 (reference)")
    ap.add_argument("--drafter")
    ap.add_argument("--drafter-out")
    args = ap.parse_args()
    if args.dense and args.vision == "meta":
        ap.error("--dense writes a dense model: use --vision none or --vision bf16")
    if args.int4 and args.out:
        build_target(args)
    if args.drafter and args.drafter_out:
        build_drafter(args)


if __name__ == "__main__":
    main()
