"""Time one decoding step's routed-expert compute for a whole model, the
ways an offloaded layer can do it, with synthetic quantized experts of a
given shape. Isolates compute from reading and routing.

  python expert_compute.py HIDDEN INTER EXPERTS TOP_K LAYERS BITS_UP BITS_DOWN

Ways:
  gather   one gather_qmm per projection over the layer's full stack (what
           an in-memory model does);
  each     each expert with its own quantized_matmul (the fork's decode);
  each_c   the same, under mx.compile;
  stack    a stack of just the step's experts, then gather_qmm.
Each way: per-step time with a sync after every layer (as offloading has
to), and without (all layers in one graph).
"""
import sys
import time

import mlx.core as mx
import mlx.nn as nn


def qz(w, bits):
    return mx.quantize(w, group_size=64, bits=bits)


def main():
    H, I, E, K, L, bu, bd = map(int, sys.argv[1:8])
    mx.random.seed(0)
    layers = []
    for _ in range(L):
        parts = {}
        for name, shape, bits in (("gate", (E, I, H), bu), ("up", (E, I, H), bu), ("down", (E, H, I), bd)):
            w = mx.random.normal(shape) * 0.02
            parts[name] = (*qz(w, bits), bits)
        mx.eval(parts)
        layers.append(parts)
    # Per-expert arrays (as the offload cache holds them).
    per = [
        {e: {n: (p[0][e], p[1][e], p[2][e], p[3]) for n, p in layer.items()} for e in range(E)}
        for layer in layers
    ]
    mx.eval(per)
    x = mx.random.normal((1, H)).astype(mx.bfloat16)
    idx = [mx.random.permutation(E)[:K] for _ in range(L)]
    mx.eval(x, idx)
    picks = [i.tolist() for i in idx]

    def qmm(x, w, s, b, bits):
        return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=bits)

    def one(x, a):
        h = nn.silu(qmm(x, *a["gate"])) * qmm(x, *a["up"])
        return qmm(h, *a["down"])

    one_c = mx.compile(one)

    def gather(l, x):
        p = layers[l]
        i = idx[l].reshape(1, K)
        xe = mx.expand_dims(x, (-2, -3))

        def g(xx, name):
            w, s, b, bits = p[name]
            return mx.gather_qmm(xx, w, s, b, rhs_indices=i, transpose=True, group_size=64, bits=bits)

        h = nn.silu(g(xe, "gate")) * g(xe, "up")
        return g(h, "down").sum(axis=-3).reshape(1, -1) if False else g(h, "down").squeeze()

    def each(l, x, f=one):
        return mx.concatenate([f(x, per[l][e]) for e in picks[l]], axis=0)

    def stack(l, x):
        arrs = [per[l][e] for e in picks[l]]
        st = {n: tuple(mx.stack([a[n][j] for a in arrs]) for j in range(3)) + (arrs[0][n][3],) for n in ("gate", "up", "down")}
        i = mx.arange(K).reshape(1, K)
        xe = mx.expand_dims(x, (-2, -3))

        def g(xx, name):
            w, s, b, bits = st[name]
            return mx.gather_qmm(xx, w, s, b, rhs_indices=i, transpose=True, group_size=64, bits=bits)

        h = nn.silu(g(xe, "gate")) * g(xe, "up")
        return g(h, "down").squeeze()

    ways = {"gather": gather, "each": each, "each_c": lambda l, x: each(l, x, one_c), "stack": stack}
    for name, f in ways.items():
        for sync in (True, False):
            for rep in range(2):  # first rep warms up
                t = time.perf_counter()
                for _ in range(20):
                    h = x
                    outs = []
                    for l in range(L):
                        y = f(l, h)
                        outs.append(y)
                        if sync:
                            mx.eval(y)
                    mx.eval(outs)
                ms = (time.perf_counter() - t) / 20 * 1000
            print(f"{name:7s} sync={sync!s:5s} {ms:6.2f} ms/step")


if __name__ == "__main__":
    main()
