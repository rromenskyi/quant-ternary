export PATH=/tmp/.local/bin:$PATH
pip install -q --user huggingface_hub hf_xet 2>/dev/null
export HF_TOKEN=$(cat /w/hf/token) HF_HOME=/tmp/hfhome
G=/w/gguf/img
F=roman220220/FLUX.3-Image-Klein-GGUF; Z=roman220220/Z-Image-Turbo-GGUF; M=roman220220/Ming-Image-0.2-Design-GGUF
same() { # repo name file -> 0 if the published file has the same sha256
  python - "$1" "$2" "$3" <<'PY'
import hashlib, sys
from huggingface_hub import HfApi
repo, name, path = sys.argv[1:]
info = HfApi().get_paths_info(repo, [name], expand=True)
oid = info[0].lfs.sha256 if info and info[0].lfs else None
h = hashlib.sha256()
with open(path, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
sys.exit(0 if oid == h.hexdigest() else 1)
PY
}
up() { if same "$1" "$3" "$2"; then echo "SAME $1/$3"; return; fi
  for i in 1 2 3; do hf upload "$1" "$2" "$3" --commit-message "Keep 1-D norm weights in f32 (sd.cpp converter quantized them)" > /tmp/up.err 2>&1 && { echo "UP $1/$3"; return; }; sleep 30; done
  echo "FAIL $1/$3: $(tail -2 /tmp/up.err | tr '\n' ' ')"; }
for t in q8_0 q6_K q5_K q4_K; do up $F $G/flux-3-image-klein-$t.gguf flux-3-image-klein-$t.gguf; done
for t in q8_0 q4_K; do up $F $G/flux-3-image-klein-base-$t.gguf flux-3-image-klein-base-$t.gguf; done
for t in q8_0 q4_K; do up $F $G/text-encoder-qwen3-vl-4b-$t.gguf text-encoder-qwen3-vl-4b-$t.gguf; done
for t in q8_0 q6_K q4_K; do up $Z $G/z-image-turbo-$t.gguf z-image-turbo-$t.gguf; done
up $Z $G/text-encoder-qwen3-4b-q8_0.gguf text-encoder-qwen3-4b-q8_0.gguf
for t in q8_0 q6_K q4_K; do up $M $G/ming-image-0.2-design-$t.gguf ming-image-0.2-design-$t.gguf; done
for t in q8_0 q4_K; do up $M $G/text-encoder-ling-mini-2.0-ming-image-0.2-$t.gguf text-encoder-ling-mini-2.0-ming-image-0.2-$t.gguf; done
rm -f /w/hf/token; echo REUPLOAD_DONE
