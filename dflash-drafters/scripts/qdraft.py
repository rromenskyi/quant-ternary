import json, sys, time
from pathlib import Path
import mlx.core as mx, mlx.nn as nn
from mlx_lm import load
from mlx_lm.utils import load_model
from mlx_lm.generate import dflash_generate_step
target, drafter = sys.argv[1], sys.argv[2]
model, tok = load(target, model_config={"experts_on_disk": "auto"})
text = "Write a Python function that merges two sorted lists, then explain it briefly."
prompt = mx.array(tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)))
for bits in (None, 8, 4):
    d, _ = load_model(Path(drafter))
    if bits:
        nn.quantize(d, group_size=64, bits=bits, class_predicate=lambda p, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0)
        mx.eval(d.parameters())
    d.bind(model)
    # draft pass time
    dc = d.make_cache(); ctx = mx.random.normal((1, 4, 8 * 2048)).astype(mx.bfloat16)
    for c in dc: c.offset = 100
    blk = mx.concatenate([mx.array([[100]]), mx.full((1, 15), d.args.mask_token_id, mx.uint32)], axis=1)
    mx.eval(d.propose(blk, ctx, dc)); ts = []
    for _ in range(8):
        for c in dc: c.trim(4)
        t = time.perf_counter(); mx.eval(d.propose(blk, ctx, dc)); ts.append(time.perf_counter() - t)
    ts.sort()
    runs, cur = [], 0
    for t_, lp, fd in dflash_generate_step(prompt, model, d, num_draft_tokens=15, adaptive=False, max_tokens=120):
        if fd: cur += 1
        else: runs.append(cur); cur = 0
    runs = runs[1:]
    print(json.dumps({"bits": bits or 16, "draft_ms": round(1000 * ts[4], 1), "mean_accepted": round(sum(runs) / len(runs), 2), "iterations": len(runs)}), flush=True)
