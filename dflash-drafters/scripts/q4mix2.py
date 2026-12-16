import sys
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.utils import load_model
from mlx_lm.generate import dflash_generate_step
Q, DR, shift, which = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
model, tok = load(Q, model_config={"experts_on_disk": "auto", "mmap_lookup_tables": True})
lm = getattr(model, "language_model", model)
d, _ = load_model(Path(DR))
ids = [i + shift for i in d.args.target_layer_ids]
store = {}
for slot, i in enumerate(ids):
    gr = getattr(lm.layers[i], which + "_hyper_connection")
    cls = gr.__class__
    def make(slot, cls):
        class Tap(cls):
            def __call__(self, h):
                out = super().__call__(h)
                store[slot] = out[0] if isinstance(out, tuple) else out
                return out
        return Tap
    gr.__class__ = make(slot, cls)
real = d.propose
def propose(block, context, cache):
    S = context.shape[1]
    ctx = mx.concatenate([store[s] for s in range(len(ids))], axis=-1)[:, :S]
    if ctx.shape[1] < S:
        ctx = mx.concatenate([mx.zeros((1, S - ctx.shape[1], ctx.shape[2]), ctx.dtype), ctx], axis=1)
    return real(block, ctx.astype(mx.bfloat16), cache)
d.propose = propose
text = "Write a Python function that merges two sorted lists, then explain it briefly."
prompt = mx.array(tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)))
runs, cur = [], 0
for t, lp, fd in dflash_generate_step(prompt, model, d, num_draft_tokens=7, adaptive=False, max_tokens=80):
    if fd: cur += 1
    else: runs.append(cur); cur = 0
runs = runs[1:]
print("shift", shift, which, "mix: mean accepted", round(sum(runs) / max(1, len(runs)), 2), "iterations", len(runs), flush=True)
