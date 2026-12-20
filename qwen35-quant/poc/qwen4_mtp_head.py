"""The MTP head for the Qwen4-35B-A3B MLX build (model-mtp.safetensors),
calibrated on the published build's own backbone, in three variants to
compare: GPTQ (gptq_qwen35.py --head-only), round-to-nearest, bf16.

  hidden    the MLX build's final hyper-connection streams (before the mixer)
            for gptq_qwen35.py's calibration chunks -> <out>/hidden.pt, chunks.pt
  assemble  a model dir = the MLX build (symlinks) + the head as one variant:
            gptq (codes from layers/mtp.safetensors), rtn, bf16
  check     a model dir with the head: greedy MTP vs plain decoding (same
            tokens up to where bf16 rounding splits them), first-draft
            acceptance on wikitext / code (check_mlx.py's), tokens/s

    python qwen4_mtp_head.py hidden --model MLX --hf SNAPSHOT --out W/hidden \\
        --calib wikitext:D/wiki.train.raw --calib code:D/code.txt
    python gptq_qwen35.py --model SNAPSHOT --work W/gptq --recipe mtp=8 --head-only W/hidden \\
        --calib wikitext:D/wiki.train.raw --calib code:D/code.txt
    python qwen4_mtp_head.py assemble --model MLX --hf SNAPSHOT --variant gptq \\
        --gptq W/gptq/layers/mtp.safetensors --out W/v-gptq
    python qwen4_mtp_head.py check --model W/v-gptq --wikitext D/wiki.test.raw \\
        --code D/code.test.txt --out W/check-gptq.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

HERE = Path(__file__).resolve().parent
BITS, GROUP = 8, 64


def head_predicate(path: str, module) -> bool:
    """The head's quantized modules: as the backbone's, the router, the
    shared-expert gate and the hyper-connection mixers stay bf16."""
    return (hasattr(module, "to_quantized") and not path.endswith("mlp.gate")
            and not path.endswith("shared_expert_gate") and "hyper_connection" not in path)


def cmd_hidden(args) -> None:
    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, str(HERE))
    from gptq_qwen35 import load_chunks
    from mlx_lm import load

    tok = AutoTokenizer.from_pretrained(args.hf)
    chunks = load_chunks(args.calib, tok, args.calib_chunks, args.calib_chunk_tokens)
    model, _ = load(args.model)
    hidden = []
    for c in chunks:
        h = model.backbone(mx.array(c.numpy()))
        mx.eval(h)
        hidden.append(torch.from_numpy(np.array(h.astype(mx.float32))).to(torch.bfloat16))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(hidden, out / "hidden.pt")
    torch.save(chunks, out / "chunks.pt")
    print(f"{len(chunks)} chunks, hidden {tuple(hidden[0].shape)} -> {out}")


def raw_head(hf: Path) -> dict[str, mx.array]:
    """The checkpoint's mtp.* tensors, plus one model.language_model.* tensor:
    with HF names in the weights the fork's sanitize folds the norms (1 + w)."""
    index = json.load(open(hf / "model.safetensors.index.json"))["weight_map"]
    out = {}
    for shard in sorted({f for k, f in index.items() if k.startswith("mtp.")}):
        t = mx.load(str(hf / shard))
        out.update({k: v for k, v in t.items() if k.startswith("mtp.")})
    marker = next(k for k in index if k.startswith("model.language_model.") and k.endswith("norm.weight"))
    out[marker] = mx.load(str(hf / index[marker]))[marker]
    return out


def gptq_parts(g: dict[str, mx.array]) -> dict[str, tuple]:
    """Head module path -> (codes, scales, biases) from layers/mtp.safetensors;
    the fused experts split like the fork's sanitize."""
    out = {}
    for key in g:
        if not key.endswith(".gptq_codes"):
            continue
        base = key[: -len(".gptq_codes")]
        C, S, B = g[key], g[base + ".gptq_scales"], g[base + ".gptq_biases"]
        path = base.removeprefix("mtp.").removesuffix(".weight")
        if path.endswith("mlp.experts.gate_up_proj"):
            p = path[: -len("experts.gate_up_proj")] + "switch_mlp."
            mid = C.shape[-2] // 2
            out[p + "gate_proj"] = (C[..., :mid, :], S[..., :mid, :], B[..., :mid, :])
            out[p + "up_proj"] = (C[..., mid:, :], S[..., mid:, :], B[..., mid:, :])
        elif path.endswith("mlp.experts.down_proj"):
            out[path[: -len("experts.down_proj")] + "switch_mlp.down_proj"] = (C, S, B)
        else:
            out[path] = (C, S, B)
    return out


def cmd_assemble(args) -> None:
    sys.path.insert(0, str(HERE))
    from convert_mlx import pack
    from mlx_lm.models.qwen4_exp import ModelArgs, checkpoint
    from mlx_lm.models.qwen4_exp.model import MTP

    src, out = Path(args.model), Path(args.out)
    config = json.load(open(src / "config.json"))
    text = ModelArgs.from_dict(config).text
    if not text.mtp_num_hidden_layers:
        raise SystemExit("config.json has no mtp_num_hidden_layers")
    head = MTP(text)
    weights = checkpoint.sanitize(SimpleNamespace(model={}, mtp=head), raw_head(Path(args.hf)))
    head.load_weights([(k[len("mtp."):], v) for k, v in weights.items() if k.startswith("mtp.")], strict=True)

    quantized = []
    if args.variant in ("gptq", "rtn"):
        nn.quantize(head, group_size=GROUP, bits=BITS, class_predicate=head_predicate)
        quantized = sorted(p for p, m in head.named_modules() if hasattr(m, "scales"))
    if args.variant == "gptq":
        parts = gptq_parts(mx.load(args.gptq))
        if set(parts) != set(quantized):
            raise SystemExit(f"GPTQ file vs quantized modules: missing {sorted(set(quantized) - set(parts))}, "
                             f"extra {sorted(set(parts) - set(quantized))}")
        mods = dict(head.named_modules())
        changed = total = 0
        new = []
        for p, (C, S, B) in parts.items():
            m = mods[p]
            packed = mx.array(pack(np.array(C), BITS))
            if packed.shape != m.weight.shape or S.shape != m.scales.shape:
                raise SystemExit(f"{p}: shapes {packed.shape} {S.shape} vs {m.weight.shape} {m.scales.shape}")
            changed += int((packed != m.weight).sum().item())
            total += packed.size
            new += [(p + ".weight", packed), (p + ".scales", S.astype(m.scales.dtype)),
                    (p + ".biases", B.astype(m.biases.dtype))]
        head.load_weights(new, strict=False)
        print(f"GPTQ codes: {100 * changed / total:.2f} % of the packed words differ from round-to-nearest")

    params = {"mtp." + k: v for k, v in tree_flatten(head.parameters())}
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("config.json", "model.safetensors.index.json", "model-mtp.safetensors"):
            link = out / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
    mx.save_safetensors(str(out / "model-mtp.safetensors"), params, metadata={"format": "mlx"})
    index = json.load(open(src / "model.safetensors.index.json"))
    index["weight_map"] = {k: v for k, v in index["weight_map"].items() if not k.startswith("mtp.")}
    index["weight_map"].update({k: "model-mtp.safetensors" for k in params})
    size = sum(v.nbytes for v in params.values())
    if "total_size" in index.get("metadata", {}):
        index["metadata"]["total_size"] += size
    json.dump(index, open(out / "model.safetensors.index.json", "w"), indent=2)
    for key in ("quantization", "quantization_config"):
        if key in config:
            config[key] = {k: v for k, v in config[key].items() if not k.startswith("mtp.")}
            config[key].update({"mtp." + p: {"group_size": GROUP, "bits": BITS} for p in quantized})
    json.dump(config, open(out / "config.json", "w"), indent=2)
    print(f"{args.variant}: {len(params)} tensors, {size / 1e9:.2f} GB, {len(quantized)} quantized modules -> {out}")


def cmd_check(args) -> None:
    sys.path.insert(0, str(HERE))
    from check_mlx import mtp_acceptance
    from mlx_lm import load
    from mlx_lm.generate import generate_step, mtp_generate_step

    model, tok = load(args.model)
    if getattr(model, "mtp", None) is None:
        raise SystemExit("no MTP head loaded")
    result = {"model": args.model}
    messages = [{"role": "user", "content": "Write a Python function that merges overlapping intervals, "
                 "with a docstring and three unit tests."}]
    prompt = mx.array(tok.apply_chat_template(messages, add_generation_prompt=True))
    n = args.tokens

    t0 = time.perf_counter()
    plain = [int(t) for t, _ in generate_step(prompt, model, max_tokens=n)]
    result["plain_tok_s"] = n / (time.perf_counter() - t0)
    for k in (1, 2, 3):
        t0 = time.perf_counter()
        out = list(mtp_generate_step(prompt, model, num_draft_tokens=k, max_tokens=n))
        secs = time.perf_counter() - t0
        toks = [t for t, _, _ in out]
        same = next((i for i, (a, b) in enumerate(zip(toks, plain)) if a != b), min(len(toks), len(plain)))
        drafted = sum(d for _, _, d in out)
        result[f"mtp{k}"] = {"tok_s": n / secs, "same_as_plain": same, "from_drafts": drafted / len(out)}
        print(f"k={k} (adaptive): {n / secs:.1f} tok/s vs plain {result['plain_tok_s']:.1f}, "
              f"{100 * drafted / len(out):.0f} % of tokens from drafts, same as plain for {same}/{n}", flush=True)
    for name, path in (("wiki", args.wikitext), ("code", args.code)):
        result[f"accept_{name}"] = mtp_acceptance(model, tok, path)
        print(f"first-draft acceptance {name}: {result[f'accept_{name}']:.3f}", flush=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print("CHECK_DONE")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hidden")
    h.add_argument("--model", required=True)
    h.add_argument("--hf", required=True, help="the HF snapshot (its tokenizer, as gptq_qwen35.py's)")
    h.add_argument("--out", required=True)
    h.add_argument("--calib", action="append", required=True)
    h.add_argument("--calib-chunks", type=int, default=128)
    h.add_argument("--calib-chunk-tokens", type=int, default=512)
    a = sub.add_parser("assemble")
    a.add_argument("--model", required=True)
    a.add_argument("--hf", required=True)
    a.add_argument("--variant", choices=("gptq", "rtn", "bf16"), required=True)
    a.add_argument("--gptq", help="gptq_qwen35.py --head-only's layers/mtp.safetensors")
    a.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--model", required=True)
    c.add_argument("--wikitext", required=True)
    c.add_argument("--code", required=True)
    c.add_argument("--tokens", type=int, default=256)
    c.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "assemble" and args.variant == "gptq" and not args.gptq:
        ap.error("--variant gptq needs --gptq")
    {"hidden": cmd_hidden, "assemble": cmd_assemble, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
