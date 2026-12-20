import logging, subprocess, sys, time, os
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
import mlx.core as mx
from mlx_lm import load
def state(tag):
    lvl = subprocess.run(["sysctl","-n","kern.memorystatus_level"],capture_output=True,text=True).stdout.strip()
    fp = subprocess.run(["footprint","-p",str(os.getpid())],capture_output=True,text=True).stdout
    fpl = next((l.split(":",1)[1].strip() for l in fp.splitlines() if "phys_footprint:" in l), "?")
    print(f"[{tag}] level {lvl}% active {mx.get_active_memory()/2**30:.2f} GB cache {mx.get_cache_memory()/2**30:.2f} GB footprint {fpl}", flush=True)
state("start")
model, tok = load(sys.argv[1], model_config={"experts_on_disk": "auto", "mmap_lookup_tables": True}, lazy=True)
state("built lazy")
from mlx.utils import tree_flatten
params = tree_flatten(model.parameters())
big = sorted(((v.nbytes, k) for k, v in params), reverse=True)[:6]
print("largest params:", [(k, round(n/2**30,2)) for n, k in big])
import threading
stop = False
def tracer():
    while not stop:
        state("trace"); time.sleep(3)
th = threading.Thread(target=tracer, daemon=True); th.start()
t0 = time.time()
mx.eval(model.parameters())
state("params evaluated")
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
prompt = tok.apply_chat_template([{"role": "user", "content": "Write a haiku about SSDs."}], add_generation_prompt=True, tokenize=False)
n = 0
for r in stream_generate(model, tok, prompt, max_tokens=int(sys.argv[2]), sampler=make_sampler(0.0), num_draft_tokens=0):
    n += 1
    if n in (1, 10, 30):
        state(f"token {n}")
stop = True
print("decode tps", round(r.generation_tps, 2), "prompt tps", round(r.prompt_tps, 1), repr(r.text if hasattr(r, 'text') else ''))
