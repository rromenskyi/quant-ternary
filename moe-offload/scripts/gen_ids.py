"""Greedy token ids for a model config, to compare offloaded against in
memory token by token. With --logits-at N: the top two logits after the
prompt plus the first N generated ids given (a list in --ids).

  python gen_ids.py MODEL CONFIG_JSON TOKENS [--mtp N] [--prompt FILE]
  python gen_ids.py MODEL CONFIG_JSON 0 --margin IDS_JSON POS
"""
import argparse
import json

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("config")
p.add_argument("tokens", type=int)
p.add_argument("--mtp", type=int, default=0)
p.add_argument("--prompt", default=None)
p.add_argument("--margin", nargs=2)
a = p.parse_args()
model, tok = load(a.model, model_config=json.loads(a.config))
text = open(a.prompt).read() if a.prompt else "Write a Python function that merges two sorted lists, then explain it briefly."
prompt = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
if a.margin:
    ids, pos = json.loads(open(a.margin[0]).read()), int(a.margin[1])
    base = tok.encode(prompt, add_special_tokens=False) if not prompt.startswith(tok.bos_token or "\0") else tok.encode(prompt)
    x = mx.array(base + ids[:pos])[None]
    logits = model(x)[0, -1].astype(mx.float32)
    top = mx.argsort(-logits)[:3].tolist()
    print(json.dumps({"top": top, "logits": [logits[i].item() for i in top], "ref_next": ids[pos]}))
else:
    out = [r.token for r in stream_generate(model, tok, prompt, max_tokens=a.tokens, sampler=make_sampler(0.0), num_draft_tokens=a.mtp)]
    print(json.dumps(out))
