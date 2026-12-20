import json, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.utils import load_model
from mlx_lm.models.cache import make_prompt_cache
target, drafter = sys.argv[1], sys.argv[2]
cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
model, tok = load(target, model_config=cfg)
d, _ = load_model(Path(drafter)); d.bind(model)
lm = getattr(model, "language_model", model)
text = "Write a Python function that merges two sorted lists, then explain it briefly."
p = mx.array(tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)))
cache = make_prompt_cache(model)
mx.eval(model(p[None], cache=cache))
def timeit(f, n=6):
    f(); ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    ts.sort(); return round(1000 * ts[len(ts)//2], 1)
from mlx_lm.models.cache import trim_prompt_cache
def step(L):
    def f():
        sink = []
        out = lm.logits_from_backbone(lm.backbone(mx.array([[100]*L]), cache, ssm_sink=sink))
        mx.eval(out)
        lm.rollback_speculative_cache(cache, sink, 0, L)
    return f
res = {f"verify_{L}": timeit(step(L)) for L in (1, 2, 4, 8, 16)}
dc = d.make_cache()
ctx = mx.random.normal((1, 4, 8 * 2048)).astype(mx.bfloat16)
for c in dc: c.offset = p.size
def draft(k):
    def f():
        blk = mx.concatenate([mx.array([[100]]), mx.full((1, k), d.args.mask_token_id, mx.uint32)], axis=1)
        mx.eval(d.propose(blk, ctx, dc))
        for c in dc: c.trim(4) if hasattr(c, "trim") else None
    return f
res.update({f"draft_{k}": timeit(draft(k)) for k in (3, 7, 15)})
print(json.dumps(res))
