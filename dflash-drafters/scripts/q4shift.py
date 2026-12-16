import sys
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.utils import load_model
from mlx_lm.generate import dflash_generate_step
Q, DR = sys.argv[1], sys.argv[2]
model, tok = load(Q, model_config={"experts_on_disk": "auto", "mmap_lookup_tables": True})
lm = getattr(model, "language_model", model)
mixer = lm.model.hyper_connection_mixer
d, _ = load_model(Path(DR))
d.args.target_layer_ids = tuple(i - 1 for i in d.args.target_layer_ids)
real = d.propose
text = "Write a Python function that merges two sorted lists, then explain it briefly."
prompt = mx.array(tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)))
n_layers, H = len(d.target_layer_ids), 2048
def make(kind):
    def propose(block, context, cache):
        B, S, _ = context.shape
        x = context.reshape(B, S, n_layers, -1)
        if kind == "mixer":
            parts = [mixer(x[:, :, i]) for i in range(n_layers)]
            ctx = mx.concatenate(parts, axis=-1)
        else:
            x = x.reshape(B, S, n_layers, -1, H)
            ctx = {"mean": x.mean(axis=3), "sum": x.sum(axis=3), "first": x[:, :, :, 0]}[kind].reshape(B, S, -1)
        return real(block, ctx.astype(context.dtype), cache)
    return propose
for kind in ("mixer", "mean"):
    d.propose = make(kind)
    runs, cur = [], 0
    for t, lp, fd in dflash_generate_step(prompt, model, d, num_draft_tokens=7, adaptive=False, max_tokens=60):
        if fd: cur += 1
        else: runs.append(cur); cur = 0
    runs = runs[1:]
    print(kind, "mean accepted", round(sum(runs) / max(1, len(runs)), 2), "iterations", len(runs), flush=True)
