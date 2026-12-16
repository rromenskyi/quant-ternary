import sys, time
from pathlib import Path
import mlx.core as mx, mlx.nn as nn
from mlx_lm.utils import load_model
d, _ = load_model(Path(sys.argv[1]))
emb = nn.Embedding(d.args.vocab_size, 2048); head = nn.Linear(2048, d.args.vocab_size, bias=False)
emb.update({"weight": emb.weight.astype(mx.bfloat16)}); head.update({"weight": head.weight.astype(mx.bfloat16)}); mx.eval(emb, head)
class T(nn.Module):
    def __init__(s): super().__init__(); s.embed_tokens = emb; s.lm_head = head
d.bind(T())
dc = d.make_cache(); ctx = mx.random.normal((1, 4, 8 * 2048)).astype(mx.bfloat16)
for c in dc: c.offset = 100
blk = mx.concatenate([mx.array([[100]]), mx.full((1, 15), d.args.mask_token_id, mx.uint32)], axis=1)
def med(f, n=10):
    f(); ts=[]
    for _ in range(n):
        for c in dc: c.trim(4)
        t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    ts.sort(); return round(1000*ts[n//2],1)
def hidden_only():
    h = d._target["embed"](blk) * d._target["scale"]; x = d.hidden_norm(d.fc(ctx))
    for layer, c in zip(d.layers, dc): h = layer(h, x, d.rope, c)
    mx.eval(d.norm(h[:, 1:]))
def full(): mx.eval(d.propose(blk, ctx, dc))
hh = None
def sel():
    mx.eval(d.candidate_selector(H, L, blk[:, 0]))
h = d._target["embed"](blk) * d._target["scale"]; x = d.hidden_norm(d.fc(ctx))
for layer, c in zip(d.layers, dc): h = layer(h, x, d.rope, c)
H = d.norm(h[:, 1:]); L = d.logits(H); mx.eval(H, L)
print("full", med(full), "ms; layers only", med(hidden_only), "ms; selector only", med(sel), "ms")
csel = mx.compile(d.candidate_selector.__call__)
def sel_c(): mx.eval(csel(H, L, blk[:, 0]))
print("selector compiled", med(sel_c), "ms")
