"""Perplexity and KL divergence of MLX builds against a reference MLX build,
on the same token windows (wikitext-2 test + held-out Python code).

    python kl_mlx.py --ref out/mlx-fp32s --cand out/mlx-bf16s [--cand ...] \
        --wikitext data/wiki.test.raw --code data/code.test.txt --out results.json

The reference's log-probs are computed once per window and kept on the host,
so the reference and each candidate are never loaded at the same time.
"""
import argparse
import gc
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load


def windows(tokenizer, path, n, length):
    ids = tokenizer.encode(open(path, encoding="utf-8").read())
    step = (len(ids) - 1) // n
    return [ids[i * step : i * step + length + 1] for i in range(n)]


def logprobs(model, ids):
    x = mx.array(ids[:-1])[None]
    logits = model(x)[0].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(lp)
    return lp


def ref_pass(path, sets):
    model, tok = load(path)
    out = {}
    for name, wins in sets.items():
        rows = []
        for ids in wins:
            lp = logprobs(model, ids)
            tgt = mx.array(ids[1:])
            nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
            # keep top-k of the reference to bound host memory, plus full NLL
            rows.append((np.array(lp.astype(mx.float16)), np.array(nll)))
        out[name] = rows
    del model
    gc.collect()
    mx.clear_cache()
    return out, tok


def cand_pass(path, sets, ref):
    model, _ = load(path)
    res = {}
    t0 = time.time()
    for name, wins in sets.items():
        nll_all, kl_all, agree = [], [], []
        for ids, (rlp16, rnll) in zip(wins, ref[name]):
            lp = logprobs(model, ids)
            tgt = mx.array(ids[1:])
            nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
            rlp = mx.array(rlp16).astype(mx.float32)
            rlp = rlp - mx.logsumexp(rlp, axis=-1, keepdims=True)  # fp16 rounding
            kl = (mx.exp(rlp) * (rlp - lp)).sum(-1)
            top = (mx.argmax(rlp, -1) == mx.argmax(lp, -1)).astype(mx.float32)
            mx.eval(nll, kl, top)
            nll_all.append(np.array(nll))
            kl_all.append(np.array(kl))
            agree.append(np.array(top))
        nll_all, kl_all, agree = map(np.concatenate, (nll_all, kl_all, agree))
        rn = np.concatenate([r[1] for r in ref[name]])
        res[name] = {
            "ppl": float(np.exp(nll_all.mean())),
            "ref_ppl": float(np.exp(rn.mean())),
            "kl_mean": float(kl_all.mean()),
            "kl_p99": float(np.percentile(kl_all, 99)),
            "top1_agree": float(agree.mean()),
            "tokens": int(len(nll_all)),
        }
    res["seconds"] = time.time() - t0
    res["peak_gb"] = mx.get_peak_memory() / 1e9
    del model
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", action="append", default=[])
    ap.add_argument("--wikitext")
    ap.add_argument("--code")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--out")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.ref)
    sets = {}
    if args.wikitext:
        sets["wikitext"] = windows(tok, args.wikitext, args.n, args.length)
    if args.code:
        sets["code"] = windows(tok, args.code, args.n, args.length)
    ref, _ = ref_pass(args.ref, sets)
    results = {"ref": args.ref}
    for c in args.cand:
        results[c] = cand_pass(c, sets, ref)
        print(c, json.dumps(results[c]), flush=True)
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
