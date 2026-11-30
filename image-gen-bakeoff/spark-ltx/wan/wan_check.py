"""Fail if any GGUF in the folder has a quantized tensor that should not be:
1-D tensors, and tensors with at most one dimension above 1 (vectors stored
as [1, n] or [1, 6, n] count too unless both of the last two dims are > 1)."""
import glob
import sys

from gguf import GGUFReader

KEEP = ("F32", "F16", "BF16")
bad = 0
for f in sorted(glob.glob(sys.argv[1] + "/*.gguf")):
    r = GGUFReader(f)
    q = [(t.name, list(t.shape)) for t in r.tensors if t.tensor_type.name not in KEEP and
         (sum(1 for d in t.shape if d > 1) < 2 or "modulation" in t.name or "norm" in t.name)]
    types = {}
    for t in r.tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    bad += len(q)
    print(f.split("/")[-1], types, "suspicious quantized:", len(q), q[:4])
print("QUANTIZED_1D_TOTAL", bad)
