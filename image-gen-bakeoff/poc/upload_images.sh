#!/bin/bash
# public GGUF repos for the measured image builds
G=/root/work/gguf
up() { # repo src name
  for i in 1 2 3; do hf upload "$1" "$2" "$3" > /root/up.err 2>&1 && { echo "UP $1/$3"; return; }; sleep 30; done
  echo "FAIL $1/$3: $(tail -2 /root/up.err | tr '\n' ' ')"
}
F=roman220220/FLUX.3-Image-Klein-GGUF; Z=roman220220/Z-Image-Turbo-GGUF; M=roman220220/Ming-Image-0.2-Design-GGUF
for r in $F $Z $M; do hf repos create $r --exist-ok >/dev/null 2>&1 || hf repo create $r >/dev/null 2>&1; done
for t in q8_0 q6_K q5_K q4_K; do up $F $G/flux3/flux-3-image-klein-$t.gguf flux-3-image-klein-$t.gguf; done
for t in q8_0 q4_K; do up $F $G/flux3-base/flux-3-image-klein-base-$t.gguf flux-3-image-klein-base-$t.gguf; done
for t in q8_0 q4_K; do up $F $G/te/qwen3-vl-4b-flux3-$t.gguf text-encoder-qwen3-vl-4b-$t.gguf; done
for t in q8_0 q6_K q4_K; do up $Z $G/zimage/z-image-turbo-$t.gguf z-image-turbo-$t.gguf; done
up $Z $G/te/qwen3-4b-zimage-q8_0.gguf text-encoder-qwen3-4b-q8_0.gguf
for t in q8_0 q6_K q4_K; do up $M $G/ming/ming-image-0.2-design-$t.gguf ming-image-0.2-design-$t.gguf; done
for t in q8_0 q4_K; do up $M $G/ming/ling-mini-2.0-ming-image-0.2-$t.gguf text-encoder-ling-mini-2.0-ming-image-0.2-$t.gguf; done
up $M /root/work/ming-src/v02/mllm/tokenizer.json tokenizer.json
echo UPLOAD_DONE
