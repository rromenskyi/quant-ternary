"""Memory over a run with layers on disk: MLX active/cache/peak and the
process footprint after each decoding step, to catch growth.

  python dense_mem.py MODEL SHARE TOKENS
"""
import resource
import subprocess
import sys
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

model_path, share, tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = {"layers_on_disk": share if share == "auto" else float(share)}
model, tok = load(model_path, model_config=cfg)
stream = getattr(model, "_layer_stream", None)
print("streamed layers", len(stream.order) if stream else 0, flush=True)


def footprint():
    out = subprocess.run(["footprint", "-p", str(__import__("os").getpid())], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "phys_footprint:" in line:
            return line.split(":", 1)[1].strip()
    return "?"


prompt = tok.apply_chat_template([{"role": "user", "content": "Write a short poem about the sea."}], add_generation_prompt=True, tokenize=False)
t0 = time.perf_counter()
for i, r in enumerate(stream_generate(model, tok, prompt, max_tokens=tokens, sampler=make_sampler(0.0))):
    if i % 5 == 0:
        print(f"step {i} active {mx.get_active_memory()/2**30:.2f} GB cache {mx.get_cache_memory()/2**30:.2f} GB "
              f"peak {mx.get_peak_memory()/2**30:.2f} GB footprint {footprint()} t {time.perf_counter()-t0:.1f}s", flush=True)
print("tok/s", round(r.generation_tps, 2), repr("".join([])))
