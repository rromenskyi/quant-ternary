"""Decode speed of the fork's experts on disk (mlx_lm/expert_offload.py),
with the time of a step split into reading, building arrays and the rest.

  python bench_fork.py MODEL SHARE PROMPT_FILE TOKENS [--pagecache|--nocache] [--no-ahead] [--out FILE]

SHARE: the part of each layer's experts kept in memory, or "full" for the
model all in memory. --pagecache: the fork at 0b4c566 (it reads past the
OS file cache) made to read through it. --nocache: the newer fork made to
read past it. --no-ahead: no router-guess read-ahead (newer fork). One JSON line per run, with
the machine's memory state before and after.
"""
import argparse
import json
import subprocess
import sys
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

import mlx_lm.expert_offload as eo


def machine():
    def sysctl(k):
        return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()

    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    get = lambda name: int(next(l for l in vm.splitlines() if l.startswith(name)).split()[-1].rstrip("."))
    return {
        "free_pct": int(sysctl("kern.memorystatus_level") or -1),
        "swap": sysctl("vm.swapusage"),
        "pageouts": get("Pageouts"),
        "file_backed_pages": get("File-backed pages"),
    }


T = {"read_s": 0.0, "read_bytes": 0, "reads": 0, "arrays_s": 0.0, "moe_s": 0.0, "moe_calls": 0,
     "sync_s": 0.0, "experts_s": 0.0}


def instrument(pagecache):
    read, arrays, call = eo._Reader.read, eo._ExpertStore._arrays, eo.OffloadedSwitchGLU._call
    experts = eo._ExpertStore.experts

    def timed_experts(self, used, keep):
        t = time.perf_counter()
        out = experts(self, used, keep)
        T["experts_s"] += time.perf_counter() - t  # wall: reads + arrays + cache
        return out

    eo._ExpertStore.experts = timed_experts

    def timed_read(self, f, off, n):
        t = time.perf_counter()
        out = read(self, f, off, n)
        T["read_s"] += time.perf_counter() - t  # summed over threads
        T["read_bytes"] += n
        T["reads"] += 1
        return out

    def timed_arrays(self, raw):
        t = time.perf_counter()
        out = arrays(self, raw)
        T["arrays_s"] += time.perf_counter() - t
        return out

    def timed_call(self, x, indices):
        t = time.perf_counter()
        mx.eval(indices)  # the sync _call does anyway: the model up to this router
        T["sync_s"] += time.perf_counter() - t
        out = call(self, x, indices)
        T["moe_s"] += time.perf_counter() - t
        T["moe_calls"] += 1
        return out

    eo._Reader.read = timed_read
    eo._ExpertStore._arrays = timed_arrays
    eo.OffloadedSwitchGLU._call = timed_call
    if pagecache:
        def fd_cached(self, f):
            import os
            with self.lock:
                if f not in self.fds:
                    self.fds[f] = os.open(f, os.O_RDONLY)
                return self.fds[f]

        eo._Reader.fd = fd_cached


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("share")
    p.add_argument("prompt")
    p.add_argument("tokens", type=int)
    p.add_argument("--pagecache", action="store_true")
    p.add_argument("--nocache", action="store_true")
    p.add_argument("--no-ahead", action="store_true")
    p.add_argument("--out")
    a = p.parse_args()

    before = machine()
    instrument(a.pagecache)
    if hasattr(eo, "_link_read_ahead"):
        init, off = eo._Reader.__init__, eo.offload_experts
        if a.nocache:
            eo._Reader.__init__ = lambda self, threads=16, page_cache=True: init(self, threads, False)
        if a.no_ahead:
            import mlx_lm.utils as mu

            def no_ahead(model, path, share, read_ahead=True, page_cache=True):
                return off(model, path, share, read_ahead=False, page_cache=page_cache)

            eo.offload_experts = no_ahead
    config = {} if a.share == "full" else {"experts_on_disk": float(a.share)}
    t0 = time.perf_counter()
    model, tok = load(a.model, model_config=config)
    load_s = time.perf_counter() - t0
    msgs = [{"role": "user", "content": open(a.prompt).read()}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    text, last = [], None
    marks = {}
    for i, r in enumerate(stream_generate(model, tok, prompt, max_tokens=a.tokens, sampler=make_sampler(0.0), num_draft_tokens=0)):
        if i == 0:
            mx.synchronize()
            marks = dict(T)
            t_first = time.perf_counter()
        text.append(r.text)
        last = r
    mx.synchronize()
    t_end = time.perf_counter()
    n = last.generation_tokens - 1
    dec = {k: T[k] - marks.get(k, 0) for k in T}
    wall = t_end - t_first
    stores = [m._expert_store for _, m in model.named_modules() if isinstance(m, eo.OffloadedSwitchGLU)]
    row = {
        "model": a.model.rstrip("/").split("/")[-1],
        "share": a.share,
        "pagecache": a.pagecache,
        "load_s": round(load_s, 1),
        "prompt_tokens": last.prompt_tokens,
        "prompt_tps": round(last.prompt_tps, 1),
        "decode_tokens": n,
        "decode_tps": round(n / wall, 2),
        "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
        "per_token_ms": {
            "all": round(1000 * wall / n, 1),
            "moe_layers": round(1000 * dec["moe_s"] / n, 1),
            "read_thread_sum": round(1000 * dec["read_s"] / n, 1),
            "arrays": round(1000 * dec["arrays_s"] / n, 1),
            "sync_wait": round(1000 * dec["sync_s"] / n, 1),
            "experts_wall": round(1000 * dec["experts_s"] / n, 1),
        },
        "read_mb_per_token": round(dec["read_bytes"] / n / 1e6, 1),
        "preads_per_token": round(dec["reads"] / n, 1),
        "offloaded_layers": len(stores),
        "read_ahead_layers": sum(1 for _, m in model.named_modules() if getattr(m, "_read_ahead", None)),
        "store_stats": dict(sum((getattr(s, "stats", None) or __import__("collections").Counter() for s in stores), __import__("collections").Counter())),
        "flags": {"nocache": a.nocache, "no_ahead": a.no_ahead},
        "text": "".join(text),
        "before": before,
        "after": machine(),
    }
    line = json.dumps(row, ensure_ascii=False)
    print(line)
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
