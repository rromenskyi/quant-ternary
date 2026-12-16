import sys
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.utils import load_model
from mlx_lm.generate import dflash_generate_step
Q, DR, shift = sys.argv[1], sys.argv[2], int(sys.argv[3])
model, tok = load(Q, model_config={"experts_on_disk": "auto", "mmap_lookup_tables": True})
lm = getattr(model, "language_model", model)
d, _ = load_model(Path(DR))
ids = [i + shift for i in d.args.target_layer_ids]
store = {}
for slot, i in enumerate(ids):
    gr = lm.layers[i].attn_hyper_connection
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
import time
n, drafted, t0 = 0, 0, None
for t, lp, fd in dflash_generate_step(prompt, model, d, max_tokens=150):
    if t0 is None: t0 = time.perf_counter()
    n += 1; drafted += bool(fd)
print("adaptive dflash tok/s", round((n - 1) / (time.perf_counter() - t0), 2), "drafted", drafted, "of", n, flush=True)
