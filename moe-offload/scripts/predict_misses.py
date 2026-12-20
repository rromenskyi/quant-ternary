"""How well can the experts a layer will miss be read a layer ahead?

Runs a MoE model all in memory, greedy, and records for every decoding step
and MoE layer the layer's input (what its router sees) and the experts the
router picked. Then replays the fork's per-layer LRU at the given shares and,
for each layer L+1, scores predictors of its experts made while layer L runs:

* router: layer L+1's router applied to layer L's input, top-k and top-2k
  (scores as each model's router computes them, without grouping);
* cooc: an online table of which L+1 experts followed each L expert,
  the k (or 2k) most frequent for the step's L experts.

For each: recall on the misses (the reads that would come early), and the
extra reads a wrong guess costs, both per token.

  python predict_misses.py MODEL PROMPT_FILE TOKENS OUT.json [--shares 0.25,0.5]
"""
import argparse
import json
from collections import OrderedDict, defaultdict

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.models import switch_layers
from mlx_lm.sample_utils import make_sampler


def routers(model):
    """id(SwitchGLU) -> a function from an input to router scores, from the
    module holding both (its gate and any score bias)."""
    out = {}
    for _, m in model.named_modules():
        glu = getattr(m, "switch_mlp", None) or getattr(m, "experts", None)
        if not isinstance(glu, switch_layers.SwitchGLU):
            continue
        gate = getattr(m, "gate", None) or getattr(m, "router", None)
        if gate is None:
            continue
        bias = None
        for name in ("expert_bias", "e_score_correction_bias"):
            for holder in (m, gate):
                if isinstance(getattr(holder, name, None), mx.array):
                    bias = getattr(holder, name)

        def score(x, gate=gate, bias=bias):
            g = gate(x)
            if isinstance(g, tuple):
                g = g[0]
            s = mx.sigmoid(g.astype(mx.float32)) if bias is not None else g.astype(mx.float32)
            return s + bias if bias is not None else s

        out[id(glu)] = score
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("tokens", type=int)
    p.add_argument("out")
    p.add_argument("--shares", default="0.125,0.25,0.5")
    a = p.parse_args()

    model, tok = load(a.model)
    score = routers(model)
    order, xs, picks = {}, defaultdict(list), defaultdict(list)
    orig = switch_layers.SwitchGLU.__call__

    def traced(self, x, indices):
        if x.shape[-2] == 1 and x.ndim >= 2 and int(np.prod(x.shape[:-1])) == 1:
            lid = order.setdefault(id(self), len(order))
            xs[lid].append(x.reshape(-1))
            picks[lid].append(np.array(indices).reshape(-1).tolist())
        return orig(self, x, indices)

    switch_layers.SwitchGLU.__call__ = traced
    msgs = [{"role": "user", "content": open(a.prompt).read()}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    for _ in stream_generate(model, tok, prompt, max_tokens=a.tokens, sampler=make_sampler(0.0), num_draft_tokens=0):
        pass
    switch_layers.SwitchGLU.__call__ = orig

    # Keep the layers every step goes through (an MTP head's layer runs
    # rarely or not at all when decoding without it), in their order.
    most = max(len(picks[l]) for l in picks)
    keep = [l for l in sorted(picks) if len(picks[l]) >= most // 2]
    xs = {i: xs[l] for i, l in enumerate(keep)}
    picks = {i: picks[l] for i, l in enumerate(keep)}
    inv = {lid: g for g, lid in order.items()}
    glus = {i: inv[l] for i, l in enumerate(keep)}
    order = {g: i for i, g in glus.items()}
    n_layers = len(keep)
    steps = min(len(picks[l]) for l in range(n_layers))
    k = len(picks[0][0])
    n_exp = {}
    for name, m in model.named_modules():
        if isinstance(m, switch_layers.SwitchGLU) and id(m) in order:
            n_exp[order[id(m)]] = m.gate_proj.num_experts if hasattr(m.gate_proj, "num_experts") else None
    # Router guesses: L+1's router on L's input.
    guess = {}
    for L in range(n_layers - 1):
        f = score.get(glus[L + 1])
        if f is None:
            continue
        X = mx.stack(xs[L][:steps])
        s = np.array(f(X))
        guess[L + 1] = np.argsort(-s, axis=-1)
    E = max(v for v in n_exp.values() if v) if any(n_exp.values()) else int(max(max(max(r) for r in picks[l]) for l in picks)) + 1

    result = {"model": a.model.rstrip("/").split("/")[-1], "steps": steps, "layers": n_layers, "top_k": k,
              "experts": E, "router_found": len(guess), "shares": {}}
    for share in [float(s) for s in a.shares.split(",")]:
        cap = max(1, round(E * share))
        caches = [OrderedDict() for _ in range(n_layers)]
        cooc = [defaultdict(lambda: defaultdict(int)) for _ in range(n_layers)]
        tot = defaultdict(float)
        for t in range(steps):
            for L in range(n_layers):
                need = set(picks[L][t])
                cache = caches[L]
                miss = need - set(cache)
                tot["misses"] += len(miss)
                if L > 0:
                    tot["misses_after_first"] += len(miss)
                    prev = picks[L - 1][t]
                    preds = {}
                    if L in guess:
                        preds["router_k"] = set(guess[L][t][:k].tolist())
                        preds["router_2k"] = set(guess[L][t][: 2 * k].tolist())
                    votes = defaultdict(int)
                    for e in prev:
                        for e2, c in cooc[L][e].items():
                            votes[e2] += c
                    ranked = [e for e, _ in sorted(votes.items(), key=lambda kv: -kv[1])]
                    preds["cooc_k"] = set(ranked[:k])
                    preds["cooc_2k"] = set(ranked[: 2 * k])
                    for name, pr in preds.items():
                        fetch = pr - set(cache)
                        tot[name + "_hit"] += len(fetch & miss)
                        tot[name + "_waste"] += len(fetch - need)
                    for e in prev:
                        for e2 in need:
                            cooc[L][e][e2] += 1
                for e in picks[L][t]:
                    if e in cache:
                        cache.move_to_end(e)
                    else:
                        cache[e] = True
                while len(cache) > cap:
                    cache.popitem(last=False)
        row = {"capacity": cap, "misses_per_token": round(tot["misses"] / steps, 2),
               "hit_rate": round(1 - tot["misses"] / (steps * n_layers * k), 3)}
        for name in ("router_k", "router_2k", "cooc_k", "cooc_2k"):
            if tot[name + "_hit"] or tot[name + "_waste"]:
                row[name] = {"miss_recall": round(tot[name + "_hit"] / max(1, tot["misses_after_first"]), 3),
                             "extra_reads_per_token": round(tot[name + "_waste"] / steps, 2)}
        result["shares"][str(share)] = row
    print(json.dumps(result, indent=1))
    json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
