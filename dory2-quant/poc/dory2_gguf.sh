#!/usr/bin/env bash
# Dory 2.0 4B -> smaller GGUFs, from NVIDIA's BF16 GGUF. Runs in the full image of NVIDIA's
# llama.cpp branch (shan18/llama.cpp@c7a2009, PR 32766 + 32765), work dir mounted at /q.
# Steps write a temporary name and rename, so a killed step is redone.
set -euo pipefail
Q=/q; O=$Q/gguf; L=$Q/logs; D=$Q/data; cd /app; mkdir -p $O $L
BASE=$Q/gguf-nv/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
N=Dory2.0-4B; IM=$O/imatrix-$N.gguf
say () { echo "$(date +%T) $*"; }

# Calibration: general text and code in turns, so any prefix holds both.
if [ ! -s $IM ]; then
  python3 - $D/calib.txt $D/calib-mixed.txt <<'PY'
import sys
t = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
# calib.txt = general text, then ~1.5 MB of code
cut = len(t) - 1_500_000; w, c = t[:cut], t[cut:]
out, i, j = [], 0, 0
while i < len(w):
    out += [w[i:i+4096], c[j:j+4096]]; i += 4096; j += 4096
open(sys.argv[2], "w").write("".join(out)); print(len(w), len(c))
PY
  say imatrix
  ./llama-imatrix -m $BASE -f $D/calib-mixed.txt -o $IM.tmp.gguf -ngl 99 -c 512 -b 512 --chunks 300 -fa on > $L/imatrix.log 2>&1
  mv $IM.tmp.gguf $IM
fi

# Loop conditioning, state update and the delta rule's gates stay BF16 (170 M params together
# with the adapters); embeddings and output Q8_0.
KEEP=(--tensor-type loop_=bf16 --tensor-type state_=bf16 --tensor-type ssm_alpha=bf16 --tensor-type ssm_beta=bf16
      --token-embedding-type q8_0 --output-tensor-type q8_0)
build () { local n=$1 base=$2; shift 2; local f=$O/$N-$n.gguf; [ -s $f ] && return 0; say "quantize $n"
  ./llama-quantize --imatrix $IM "${KEEP[@]}" "$@" $BASE $f.tmp $base 16 > $L/q-$n.log 2>&1; mv $f.tmp $f; }
HI=(--tensor-type attn_=q8_0 --tensor-type ssm_out=q8_0)
build Q8_0 Q8_0
build Q6_K-jang Q6_K "${HI[@]}" --tensor-type ffn_=q6_k
build Q4_K-jang Q4_K_M "${HI[@]}" --tensor-type ffn_up=q4_k --tensor-type ffn_down=q5_k
build Q4_K-small Q4_K_M --tensor-type attn_=q5_k --tensor-type ssm_out=q5_k --tensor-type ffn_=q4_k

for s in wiki code; do f=$D/$([ $s = wiki ] && echo wiki.test.raw || echo code.test.txt)
  for k in 4 2; do ov="--override-kv dory2.num_loops=int:$k"; B=$L/kl-$s-$k.dat
    [ -s $B ] || { say "reference $s loops $k"; ./llama-perplexity -m $BASE -f $f -ngl 99 -c 1024 -b 1024 --chunks 20 -fa on $ov \
      --kl-divergence-base $B.tmp > $L/klbase-$s-$k.log 2>&1; mv $B.tmp $B; }
    for n in Q8_0 Q6_K-jang Q4_K-jang Q4_K-small; do lg=$L/kl-$n-$s-$k.log
      grep -q "Same top" $lg 2>/dev/null || ./llama-perplexity -m $O/$N-$n.gguf -ngl 99 -c 1024 -b 1024 --chunks 20 -fa on $ov \
        --kl-divergence-base $B --kl-divergence > $lg 2>&1
      echo "$n $s loops=$k $(grep -E 'Mean PPL\(Q\)/|Mean    KLD|Same top' $lg | sed 's/.* I //' | tr -s ' ' | tr '\n' ' ')"
    done; done; done
ls -l $O; say DORY2_GGUF_DONE
