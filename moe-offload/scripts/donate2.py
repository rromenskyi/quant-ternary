import time, mlx.core as mx
R, C = 512, 256
for E in (4, 64, 256):
    S = mx.zeros((E, R, C), dtype=mx.uint32); mx.eval(S)
    new = mx.ones((1, R, C), dtype=mx.uint32); mx.eval(new)
    for rep in range(2):
        t = time.perf_counter()
        for i in range(100):
            S[mx.array([i % E])] = new
            mx.eval(S)
        dt = (time.perf_counter() - t) / 100 * 1e3
    # batch: 8 writes then one eval
    t = time.perf_counter()
    for i in range(100):
        S[mx.array([(i * 8 + j) % E for j in range(8)])] = mx.broadcast_to(new, (8, R, C))
        mx.eval(S)
    db = (time.perf_counter() - t) / 100 * 1e3
    print(f"E={E} stack {E*R*C*4/1e6:.0f} MB: single write {dt:.3f} ms, 8 writes {db:.3f} ms")
