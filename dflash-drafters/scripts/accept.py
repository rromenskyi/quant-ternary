import json, sys
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.utils import load_model
from mlx_lm.generate import dflash_generate_step
target, drafter, tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
model, tok = load(target, model_config=cfg)
d, _ = load_model(Path(drafter))
text = "Write a Python function that merges two sorted lists, then explain it briefly."
prompt = mx.array(tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)))
runs, cur = [], 0
for t, lp, from_draft in dflash_generate_step(prompt, model, d, num_draft_tokens=15, adaptive=False, max_tokens=tokens):
    if from_draft:
        cur += 1
    else:
        runs.append(cur); cur = 0
runs = runs[1:]
print("iterations", len(runs), "mean accepted drafts", round(sum(runs) / len(runs), 2), "hist", {k: runs.count(k) for k in sorted(set(runs))})
