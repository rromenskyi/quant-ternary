"""One-shot GPTQ of Dory 2.0 on MLX's affine grid, bits per component.

The recurrent block's weights are shared by all loops, so its Hessians sum the inputs of every
loop; batches take turns between the loop counts in --loops (NVIDIA recommends 2, the config says
4). Hessians are accumulated during one pass of the BF16 model, then every matrix is quantized.
Scales and biases are rounded to BF16 (how MLX stores them) before the codes are chosen, so GPTQ
compensates for that rounding too.

    python gptq_dory2.py --model DIR --work OUT --recipe attn=8,gdp=6,mlp=4 --calib a.txt --calib b.txt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[1] / "nemotron-extreme-quant" / "poc"):
    sys.path.insert(0, str(p))
from dory2_reference import MLP, Attention, load_dory2  # noqa: E402
from gptq import _affine_scale_bias  # noqa: E402

UNQUANTIZED = ("a_proj", "b_proj")  # the delta rule's decay and write strength


def targets(model):
    for i, layer in enumerate(model.model.layers):
        kind = "mlp" if isinstance(layer.mixer, MLP) else "attn" if isinstance(layer.mixer, Attention) else "gdp"
        for n, mod in layer.mixer.named_children():
            if isinstance(mod, torch.nn.Linear) and n not in UNQUANTIZED:
                yield f"model.layers.{i}.mixer.{n}", kind, mod


def gptq(W, H, bits, gs, percdamp):
    """W [out, in], H [in, in] -> codes, scales, biases (the last two exact in BF16)."""
    W = W.float().clone()
    diag = H.diagonal().clone()
    diag[diag == 0] = 1.0
    for k in range(6):
        Hd = H.clone()
        Hd.diagonal().copy_(diag + percdamp * 10**k * diag.mean())
        L, info = torch.linalg.cholesky_ex(Hd)
        if info.item() == 0:
            break
    else:
        raise RuntimeError("Hessian is not positive definite")
    del Hd
    U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    n, groups = 2**bits - 1, W.shape[1] // gs
    scale, bias = _affine_scale_bias(W.reshape(W.shape[0], groups, gs), bits)
    scale, bias = scale.bfloat16().float(), bias.bfloat16().float()
    codes = torch.zeros_like(W, dtype=torch.uint8)
    for g in range(groups):
        a, b = g * gs, (g + 1) * gs
        Wb, E, s, z = W[:, a:b].clone(), torch.zeros_like(W[:, a:b]), scale[:, g], bias[:, g]
        safe = torch.where(s == 0, 1.0, s)
        for i in range(gs):
            q = torch.clamp(torch.round((Wb[:, i] - z) / safe), 0, n)
            codes[:, a + i] = q.to(torch.uint8)
            E[:, i] = (Wb[:, i] - (q * s + z)) / U[a + i, a + i]
            Wb[:, i + 1:] -= torch.outer(E[:, i], U[a + i, a + i + 1:b])
        W[:, b:] -= E @ U[a:b, b:]
    return codes, scale, bias


def chunks(paths, tok, n, tokens):
    """n chunks of `tokens` tokens, the files taking turns, spread over each file."""
    per, out = -(-n // len(paths)), []
    texts = [Path(p).read_text(encoding="utf-8", errors="ignore") for p in paths]
    for i in range(per):
        for t in texts:
            a = i * (len(t) // per)
            ids = tok.encode(t[a:a + tokens * 8], add_special_tokens=False).ids[:tokens]
            if len(ids) == tokens:
                out.append(ids)
    return torch.tensor(out[:n])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--recipe", action="append", required=True, help="e.g. attn=8,gdp=6,mlp=4; repeat for more builds")
    ap.add_argument("--calib", action="append", required=True)
    ap.add_argument("--loops", default="4,2")
    ap.add_argument("--chunks", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--check-text", help="print the BF16 perplexity on its first 4 x 256 tokens")
    a = ap.parse_args()
    tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer.json"))
    model, _ = load_dory2(a.model)
    if a.check_text:
        text = Path(a.check_text).read_text(encoding="utf-8", errors="ignore")[:20000]
        ids = torch.tensor(tok.encode(text, add_special_tokens=False).ids[:1024], device="cuda").reshape(4, 256)
        for k in (1, 2, 4):
            lo = model(ids[:, :-1], k).float()
            print(f"bf16 loops {k} ppl {math.exp(torch.nn.functional.cross_entropy(lo.flatten(0, 1), ids[:, 1:].flatten())):.3f}", flush=True)
    H, rows, hooks = {}, {}, []
    for name, _, mod in targets(model):
        def hook(m, args, name=name):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            if name not in H:
                H[name], rows[name] = torch.zeros(x.shape[1], x.shape[1], device=x.device), 0
            H[name].addmm_(x.T, x)
            rows[name] += x.shape[0]
        hooks.append(mod.register_forward_pre_hook(hook))
    ids, loops, t0 = chunks(a.calib, tok, a.chunks, a.tokens), [int(k) for k in a.loops.split(",")], time.time()
    for j, b in enumerate(ids.split(a.batch)):
        model(b.cuda(), loops[j % len(loops)])
        print(f"batch {j + 1} loops {loops[j % len(loops)]} {time.time() - t0:.0f}s", flush=True)
    for h in hooks:
        h.remove()
    for spec in a.recipe:
        bits = {k: int(v) for k, v in (p.split("=") for p in spec.split(","))}
        out, t0 = {}, time.time()
        for name, kind, mod in targets(model):
            c, s, z = gptq(mod.weight, H[name] / rows[name], bits[kind], a.group_size, a.percdamp)
            out |= {f"{name}.codes": c.cpu(), f"{name}.scales": s.bfloat16().cpu(), f"{name}.biases": z.bfloat16().cpu()}
        tag = spec.replace("=", "").replace(",", "-")
        Path(a.work).mkdir(parents=True, exist_ok=True)
        save_file(out, f"{a.work}/{tag}.safetensors", metadata={"recipe": json.dumps(bits), "group_size": str(a.group_size)})
        print(f"{tag}: {len(out) // 3} matrices, {time.time() - t0:.0f}s", flush=True)
    print("GPTQ_DONE")


if __name__ == "__main__":
    main()
