"""KL and perplexity of MLX builds against the BF16 model, on held-out text and code.

    python kl_mlx.py --ref BF16_DIR --model DIR [--model DIR ...] --text wiki.test.raw --text code.test.txt [--loops 4,2]
"""
import argparse
import gc
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--model", action="append", required=True)
ap.add_argument("--text", action="append", required=True)
ap.add_argument("--loops", default="", help="looped models only, e.g. 4,2")
ap.add_argument("--chunks", type=int, default=20)
ap.add_argument("--tokens", type=int, default=512)
a = ap.parse_args()
tok = Tokenizer.from_file(f"{a.ref}/tokenizer.json")
loops = [int(k) for k in a.loops.split(",")] if a.loops else [None]


def logprobs(model, x, k):
    if k:
        model.set_recurrent_loops(k)
    lp = model(x[None])[0, :-1].astype(mx.float32)
    return lp - mx.logsumexp(lp, -1, keepdims=True)


jobs = []  # (text name, loops, tokens)
for text in a.text:
    ids = tok.encode(Path(text).read_text(encoding="utf-8", errors="ignore")[:4_000_000], add_special_tokens=False).ids
    start = len(ids) // 4
    for k in loops:
        jobs += [(Path(text).name, k, mx.array(ids[start + i * a.tokens:start + (i + 1) * a.tokens])) for i in range(a.chunks)]

# One model in memory at a time: the reference's log-probs wait in host RAM.
model, _ = load_model(Path(a.ref))
refs = [np.array(logprobs(model, x, k)) for _, k, x in jobs]
for path in a.model:
    del model
    gc.collect()
    mx.clear_cache()
    model, _ = load_model(Path(path))
    tot = {}
    for (name, k, x), r in zip(jobs, refs):
        r, q, y = mx.array(r), logprobs(model, x, k), x[1:, None]
        s = ((mx.exp(r) * (r - q)).sum(-1).mean().item(), (r.argmax(-1) == q.argmax(-1)).mean().item(),
             -mx.take_along_axis(q, y, 1).mean().item(), -mx.take_along_axis(r, y, 1).mean().item())
        tot[name, k] = [t + v / a.chunks for t, v in zip(tot.get((name, k), [0.0] * 4), s)]
    for (name, k), (kl, top, l, base) in tot.items():
        p, b = math.exp(l), math.exp(base)
        print(f"{Path(path).name} {name}{f' loops={k}' if k else ''}: KL {kl:.4f} top-1 {100 * top:.2f}% "
              f"ppl {p:.3f} vs bf16 {b:.3f} ({100 * (p / b - 1):+.2f}%)", flush=True)
