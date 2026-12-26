"""One-shot GPTQ of a small dense chat model (Llama-shaped layers, looped or not) on MLX's affine grid, bits per component (attention, MLP).

Hessians are summed during one pass of the BF16 model over calib-mixed.txt (text, code, chats in
ten languages); a looped model adds the inputs of every loop. Scales and biases are rounded to BF16 before the codes are chosen, as in
dory2-quant.

    python gptq_small.py --model DIR --work OUT --calib calib-mixed.txt --recipe attn=8,mlp=6 --recipe attn=8,mlp=4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[1] / "dory2-quant" / "poc", HERE.parents[1] / "nemotron-extreme-quant" / "poc"):
    sys.path.insert(0, str(p))
from gptq_dory2 import gptq  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--calib", required=True)
ap.add_argument("--recipe", action="append", required=True)
ap.add_argument("--chunks", type=int, default=384)
ap.add_argument("--tokens", type=int, default=512)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--group-size", type=int, default=64)
ap.add_argument("--percdamp", type=float, default=0.01)
a = ap.parse_args()

with torch.no_grad():
    tok = Tokenizer.from_file(f"{a.model}/tokenizer.json")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
    mods = {n: ("attn" if ".self_attn." in n else "mlp", m) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and n.startswith("model.layers.")}
    H, rows = {}, {}

    def hook(name):
        def f(_, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            if name not in H:
                H[name], rows[name] = torch.zeros(x.shape[1], x.shape[1], device=x.device), 0
            H[name].addmm_(x.T, x)
            rows[name] += x.shape[0]
        return f

    # q, k and v (and gate and up) see the same input: one Hessian each.
    share = {n: n.replace("k_proj", "q_proj").replace("v_proj", "q_proj").replace("up_proj", "gate_proj") for n in mods}
    hooks = [mods[n][1].register_forward_pre_hook(hook(n)) for n in sorted(set(share.values()))]
    ids = tok.encode(Path(a.calib).read_text(encoding="utf-8"), add_special_tokens=False).ids
    n = len(ids) // a.tokens
    pick = [i * n // a.chunks for i in range(a.chunks)] if n > a.chunks else range(n)
    x, t0 = torch.tensor([ids[i * a.tokens:(i + 1) * a.tokens] for i in pick]), time.time()
    for b in x.split(a.batch):
        model.model(b.cuda(), use_cache=False)
    for h in hooks:
        h.remove()
    print(f"{len(x)} chunks of {n}, {time.time() - t0:.0f}s", flush=True)
    for spec in a.recipe:
        bits = {k: int(v) for k, v in (p.split("=") for p in spec.split(","))}
        out, t0 = {}, time.time()
        for name, (kind, m) in mods.items():
            k = share[name]
            c, s, z = gptq(m.weight, H[k] / rows[k], bits[kind], a.group_size, a.percdamp)
            out |= {f"{name}.codes": c.cpu(), f"{name}.scales": s.bfloat16().cpu(), f"{name}.biases": z.bfloat16().cpu()}
        tag = spec.replace("=", "").replace(",", "-")
        Path(a.work).mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in out.items()}, f"{a.work}/{tag}.safetensors",
                  metadata={"recipe": json.dumps(bits), "group_size": str(a.group_size)})
        print(f"{tag}: {len(out) // 3} matrices, {time.time() - t0:.0f}s", flush=True)
print("GPTQ_DONE")
