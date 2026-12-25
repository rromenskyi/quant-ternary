"""MLX port against the Transformers code, BF16 weights in fp32, 4096 tokens (twice the sliding window),
in one pass and through the cache in pieces.  python check_port.py DIR TEXT"""
import sys

import mlx.core as mx
import numpy as np
import torch
from mlx.utils import tree_map
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from pathlib import Path

d, text = sys.argv[1:3]
mx.set_memory_limit(24 << 30)
mx.set_cache_limit(1 << 30)  # the growing KV cache leaves freed buffers of every size behind
ids = Tokenizer.from_file(f"{d}/tokenizer.json").encode(open(text).read()[:60000], add_special_tokens=False).ids[:4096]
hf = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32, trust_remote_code=True).cuda().eval()
with torch.no_grad():
    ref = hf(torch.tensor([ids]).cuda()).logits[0].log_softmax(-1).cpu().numpy()
del hf
torch.cuda.empty_cache()
m, _ = load_model(Path(d))
m.update(tree_map(lambda p: p.astype(mx.float32), m.parameters()))
r = mx.array(ref)


def show(tag, lo):
    q = lo - mx.logsumexp(lo, -1, keepdims=True)
    kl = (mx.exp(r) * (r - q)).sum(-1)
    print(f"{tag}: KL mean {kl.mean().item():.2e} max {kl.max().item():.2e}, past the window {kl[2048:].mean().item():.2e}, "
          f"top-1 {(q.argmax(-1) == r.argmax(-1)).mean().item():.4f}", flush=True)


x = mx.array(ids)[None]
show("one pass", m(x)[0])
c, out = make_prompt_cache(m), []
for a, b in [(0, 1500), (1500, 2600), (2600, 4000)] + [(i, i + 1) for i in range(4000, 4096)]:
    out.append(m(x[:, a:b], cache=c)[0])
    mx.eval(out[-1])
show("with cache", mx.concatenate(out))
