"""cProfile of decoding with experts on disk: where the CPU time goes.

  python profile_decode.py MODEL SHARE TOKENS [--no-ahead]
"""
import cProfile
import pstats
import sys

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

model_path, share, tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
import mlx_lm.expert_offload as eo

if "--no-ahead" in sys.argv:
    off = eo.offload_experts
    eo.offload_experts = lambda m, p, s, read_ahead=True, page_cache=True, resident=0.0: off(m, p, s, False, page_cache, resident)
model, tok = load(model_path, model_config={"experts_on_disk": float(share)})
prompt = tok.apply_chat_template([{"role": "user", "content": "Write a short poem about the sea."}], add_generation_prompt=True, tokenize=False)
gen = stream_generate(model, tok, prompt, max_tokens=tokens + 10, sampler=make_sampler(0.0), num_draft_tokens=0)
for _ in range(10):
    next(gen)
prof = cProfile.Profile()
prof.enable()
n = 0
for r in gen:
    n += 1
mx.synchronize()
prof.disable()
st = pstats.Stats(prof)
print("tokens", n, "total s", round(st.total_tt, 2), "per token ms", round(1000 * st.total_tt / n, 1))
st.sort_stats("tottime").print_stats(18)
