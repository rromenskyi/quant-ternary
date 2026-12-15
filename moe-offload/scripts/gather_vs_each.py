"""One decode step's experts with a sync after every layer: per-expert
quantized_matmul vs gather_qmm over a slot array, alternating the order
over several rounds so warm-up and load hit both alike.

  python gather_vs_each.py HIDDEN INTER SLOTS TOP_K LAYERS BITS_UP BITS_DOWN ROUNDS
"""
import statistics
import sys
import time

import mlx.core as mx
import mlx.nn as nn

H, I, S, K, L, bu, bd, rounds = map(int, sys.argv[1:9])
mx.random.seed(0)


def q(shape, bits):
    return mx.quantize(mx.random.normal(shape) * 0.02, group_size=64, bits=bits)


layers = []
for _ in range(L):
    parts = {n: (*q(s, b), b) for n, s, b in (("gate", (S, I, H), bu), ("up", (S, I, H), bu), ("down", (S, H, I), bd))}
    mx.eval(parts)
    per = [{n: (p[0][e], p[1][e], p[2][e], p[3]) for n, p in parts.items()} for e in range(K)]
    mx.eval(per)
    layers.append((parts, per))
x = mx.random.normal((1, H)).astype(mx.bfloat16)
slots = mx.random.permutation(S)[:K].reshape(1, K).astype(mx.uint32)
mx.eval(x, slots)


def qmm(x, w, s, b, bits):
    return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=bits)


def each(l, h):
    per = layers[l][1]
    outs = [qmm(nn.silu(qmm(h, *a["gate"])) * qmm(h, *a["up"]), *a["down"]) for a in per]
    return mx.concatenate(outs, axis=0).sum(axis=0, keepdims=True)


def gather(l, h):
    parts = layers[l][0]
    xe = mx.expand_dims(h, (-2, -3))

    def g(xx, n, sort=False):
        w, s, b, bits = parts[n]
        return mx.gather_qmm(xx, w, s, b, rhs_indices=slots, transpose=True, group_size=64, bits=bits)

    y = g(nn.silu(g(xe, "gate")) * g(xe, "up"), "down")
    return y.squeeze(-2).sum(axis=-2)


ways = {"each": each, "gather": gather}
res = {k: [] for k in ways}
for r in range(rounds):
    order = list(ways) if r % 2 == 0 else list(ways)[::-1]
    for name in order:
        f = ways[name]
        for rep in range(2):
            t = time.perf_counter()
            for _ in range(10):
                h = x
                for l in range(L):
                    h = f(l, h).astype(mx.bfloat16) * 0 + x
                    mx.eval(h)
            ms = (time.perf_counter() - t) / 10 * 1000
        res[name].append(ms)
for k, v in res.items():
    print(f"{k:7s} median {statistics.median(v):6.2f} ms/step  {[round(z, 1) for z in v]}")
