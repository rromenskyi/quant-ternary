#!/usr/bin/env bash
# Microsoft Aion 1.0 Instruct 2.3B -> GGUF with our imatrix and mixed recipes. Runs in llama.cpp's
# full-cuda image (b13642; Aion support is upstream since b13433 or so), work dir mounted at /q
# (bf16/ = the HF snapshot, data/ from make_data.py). Steps write a temporary name and rename.
set -euo pipefail
export USER=quant LOGNAME=quant
Q=/q; O=$Q/gguf; L=$Q/logs; D=$Q/data; cd /app; mkdir -p $O $L
N=Aion-1.0-Instruct-2.3B; BASE=$O/$N-BF16.gguf; IM=$O/imatrix-$N.gguf
say () { echo "$(date +%T) $*"; }
trap 'say AION_GGUF_FAILED line $LINENO' ERR
[ -s $BASE ] || { say convert; python3 convert_hf_to_gguf.py $Q/bf16 --outtype bf16 --outfile $BASE.tmp --model-name $N > $L/convert.log 2>&1; mv $BASE.tmp $BASE; }
# Text, code and chats in the model's eight languages take turns; the chats use its special tokens.
[ -s $IM ] || { say imatrix; ./llama-imatrix -m $BASE -f $D/calib-mixed.txt --parse-special -o $IM.tmp.gguf -ngl 99 -c 512 -b 2048 -ub 2048 --chunks 600 -fa on > $L/imatrix.log 2>&1; mv $IM.tmp.gguf $IM; }

build () { local n=$1 base=$2; shift 2; local f=$O/$N-$n.gguf; [ -s $f ] && return 0; say "quantize $n"
  ./llama-quantize --imatrix $IM "$@" $BASE $f.tmp $base 12 > $L/q-$n.log 2>&1; mv $f.tmp $f; }
# The embedding is also the output matrix (18 % of the weights).
E8=(--token-embedding-type q8_0); A8=(--tensor-type attn_=q8_0)
build Q8_0 Q8_0
build Q6_K-jang Q6_K "${E8[@]}" "${A8[@]}" --tensor-type ffn_=q6_k
build Q5_K-jang Q5_K_M "${E8[@]}" "${A8[@]}" --tensor-type ffn_=q5_k
build Q4_K-jang Q4_K_M "${E8[@]}" "${A8[@]}" --tensor-type ffn_up=q4_k --tensor-type ffn_gate=q4_k --tensor-type ffn_down=q5_k
build Q4_K-small Q4_K_M --token-embedding-type q6_k --tensor-type attn_=q5_k --tensor-type ffn_=q4_k

for s in wiki code multi; do case $s in wiki) f=$D/wiki.test.raw;; code) f=$D/code.test.txt;; multi) f=$D/multi.test.txt;; esac
  B=$L/kl-$s.dat; [ -s $B ] || { ./llama-perplexity -m $BASE -f $f -ngl 99 -c 1024 -b 1024 --chunks 20 -fa on --kl-divergence-base $B.tmp > $L/klbase-$s.log 2>&1; mv $B.tmp $B; }
  for n in Q8_0 Q6_K-jang Q5_K-jang Q4_K-jang Q4_K-small; do lg=$L/kl-$n-$s.log
    grep -q "Same top" $lg 2>/dev/null || ./llama-perplexity -m $O/$N-$n.gguf -ngl 99 -c 1024 -b 1024 --chunks 20 -fa on --kl-divergence-base $B --kl-divergence > $lg 2>&1
    echo "$n $s $(grep -E 'Mean PPL\(Q\)/|Mean +KLD|Same top' $lg | sed 's/.* I //' | tr -s ' ' | tr '\n' ' ')"; done; done
ls -l $O; say AION_GGUF_DONE
