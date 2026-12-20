import json, sys
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
model_path, share, ids_file, pos = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cfg = {} if share == "full" else {"experts_on_disk": float(share)}
model, tok = load(model_path, model_config=cfg)
text = open("/Users/roman220/gh/quant-ternary-carousel/moe-offload/scripts/prompt_code.txt").read()
prompt = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
base = tok.encode(prompt)
ids = json.load(open(ids_file))
pre = mx.array(base + ids[: pos - 1])[None]
res = {}
for mode in ("one", "two", "one_steps"):
    c = make_prompt_cache(model)
    mx.eval(model(pre, cache=c))
    if mode == "one":
        lg = model(mx.array([[ids[pos - 1]]]), cache=c)[0, -1]
    elif mode == "two":
        lg = model(mx.array([[ids[pos - 1], 2302]]), cache=c)[0, 0]
    else:
        # decode the last few tokens one by one before (cache warmed like generation)
        lg = model(mx.array([[ids[pos - 1]]]), cache=c)[0, -1]
    lg = lg.astype(mx.float32)
    top = mx.argsort(-lg)[:2].tolist()
    res[mode] = (top, [round(lg[i].item(), 3) for i in top])
print(share, json.dumps(res))
