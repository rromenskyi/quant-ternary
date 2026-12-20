import json, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.utils import load_model
from mlx_lm.sample_utils import make_sampler
target, drafter, mode, tokens = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cfg = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
model, tok = load(target, model_config=cfg)
prompt = tok.apply_chat_template([{"role": "user", "content": open(sys.argv[6]).read() if len(sys.argv) > 6 else "Write a Python function that merges two sorted lists, then explain it briefly."}], add_generation_prompt=True, tokenize=False)
kw = {}
if mode == "dflash":
    d, _ = load_model(Path(drafter)); kw["draft_model"] = d
elif mode == "mtp":
    kw["num_draft_tokens"] = 1
else:
    kw["num_draft_tokens"] = 0
ids, from_draft = [], 0
t0 = None
for r in stream_generate(model, tok, prompt, max_tokens=tokens, sampler=make_sampler(0.0), **kw):
    if t0 is None:
        t0 = time.perf_counter(); first = r
    ids.append(r.token); from_draft += bool(getattr(r, "from_draft", False))
dt = time.perf_counter() - t0
print(json.dumps({"mode": mode, "n": len(ids), "tps": round((len(ids) - 1) / dt, 2), "from_draft": from_draft, "prompt_tps": round(first.prompt_tps, 1), "ids": ids}))
