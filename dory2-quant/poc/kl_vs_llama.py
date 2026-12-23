"""KL of an MLX Dory2 build against a llama-perplexity --kl-divergence-base file (same tokens)."""
import struct, math, argparse
import numpy as np, mlx.core as mx
from mlx_lm.utils import load_model
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="/q/bf16"); ap.add_argument("--loops", type=int, default=4)
ap.add_argument("--f32", action="store_true"); ap.add_argument("base", nargs="+"); a = ap.parse_args()
model, _ = load_model(Path(a.model)); model.set_recurrent_loops(a.loops)
if a.f32: model.set_dtype(mx.float32)
for path in a.base:
    f = open(path, "rb"); assert f.read(8) == b"_logits_"
    n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", f.read(12))
    toks = np.frombuffer(f.read(4*n_ctx*n_chunk), np.int32).reshape(n_chunk, n_ctx)
    first, nv = n_ctx//2, 2*((n_vocab+1)//2)+4; rows = n_ctx-1-first
    print(path.split("/")[-1], "ctx", n_ctx, "chunks", n_chunk, "first tokens", toks[0,:4].tolist())
    S = np.zeros(4)
    for c in range(n_chunk):
        raw = np.frombuffer(f.read(2*nv*rows), np.uint16).reshape(rows, nv)
        hdr = np.frombuffer(raw[:, :4].tobytes(), np.float32).reshape(rows, 2)
        ref = mx.array(raw[:, 4:4+n_vocab].astype(np.float32)*hdr[:, :1]+hdr[:, 1:])
        x = mx.array(toks[c][None])
        lp = model(x)[0, first:-1].astype(mx.float32); lp = lp - mx.logsumexp(lp, -1, keepdims=True)
        y = x[0, first+1:, None]
        kl = (mx.exp(ref)*(ref-lp)).sum(-1).mean()
        s = [kl.item(), (lp.argmax(-1) == ref.argmax(-1)).mean().item(),
             -mx.take_along_axis(ref, y, 1).mean().item(), -mx.take_along_axis(lp, y, 1).mean().item()]
        S += np.array(s)
    S /= n_chunk
    print(f"  KL {S[0]:.5f}  top-1 {100*S[1]:.2f}%  ppl llama.cpp {math.exp(S[2]):.4f}  mlx {math.exp(S[3]):.4f}", flush=True)
