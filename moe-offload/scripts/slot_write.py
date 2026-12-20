import ctypes, os, tempfile, time
import mlx.core as mx, numpy as np
C, R, K = 8, 512, 256
a = mx.zeros((C, R, K), dtype=mx.uint32); mx.eval(a)
mv = memoryview(a)
print("readonly:", mv.readonly, "nbytes", mv.nbytes)
base = np.frombuffer(mv, dtype=np.uint8)
addr = base.ctypes.data
# file with known content for slot 3
data = (np.arange(R * K, dtype=np.uint32) + 7).tobytes()
fd, path = tempfile.mkstemp(); os.write(fd, data)
stride = R * K * 4
dst = (ctypes.c_char * stride).from_address(addr + 3 * stride)
n = os.preadv(fd, [memoryview(dst).cast("B")], 0)
print("read", n)
s = a[3].sum().item(); exp = int(np.arange(R * K, dtype=np.uint64).sum() + 7 * R * K)
print("GPU sees write:", s == exp % 2**32 or s == exp, s, exp)
# Does a later GPU op still see the in-place data (no stale copy)?
b = (a[3] + 0)[0, :4]; print(b.tolist())
# bf16 buffer through a uint16 twin
h = mx.zeros((4, 16), dtype=mx.bfloat16); mx.eval(h)
hv = memoryview(h); print("bf16 memoryview format", hv.format, hv.readonly)
os.close(fd); os.remove(path)
