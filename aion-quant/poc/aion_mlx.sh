#!/usr/bin/env bash
# Aion 1.0 Instruct -> MLX on a CUDA machine: check the port, GPTQ, two builds and a plain-rounding one, KL.
set -euo pipefail
Q=/q; L=$Q/logs; PY=$Q/venv/bin/python; H=$Q/poc; O=$Q/mlx; export HOME=/tmp USER=q
[ -f $Q/env.sh ] && . $Q/env.sh  # CUDA_HOME for the headers MLX compiles its kernels with
say () { echo "$(date +%T) $*"; }; trap 'say AION_MLX_FAILED line $LINENO' ERR
step () { local n=$1; shift; [ -f $L/m_$n.done ] && return 0; say $n; "$@" > $L/m_$n.log 2>&1; touch $L/m_$n.done; }
step port $PY $H/check_port.py $Q/bf16 $Q/data/wiki.test.raw; grep KL $L/m_port.log
step gptq $PY $H/gptq_aion.py --model $Q/bf16 --work $Q/gptq --calib $Q/data/calib-mixed.txt --recipe attn=8,mlp=6 --recipe attn=8,mlp=4 --recipe attn=6,mlp=4
c () { local out=$1 r=$2; shift 2; rm -rf $O/$out; step conv_$out $PY $H/convert_aion.py --hf $Q/bf16 --out $O/$out --recipe $r "$@"; }
[ -f $L/m_conv_gptq-86.done ] || c gptq-86 attn=8,mlp=6 --gptq $Q/gptq/attn8-mlp6.safetensors
[ -f $L/m_conv_gptq-84.done ] || c gptq-84 attn=8,mlp=4 --gptq $Q/gptq/attn8-mlp4.safetensors
[ -f $L/m_conv_gptq-64.done ] || c gptq-64 attn=6,mlp=4 --embed-bits 6 --gptq $Q/gptq/attn6-mlp4.safetensors
[ -f $L/m_conv_rtn-84.done ] || c rtn-84 attn=8,mlp=4
# One text at a time: the reference log-probs (200k vocabulary) wait in RAM, 8 GB per text.
for t in wiki.test.raw code.test.txt multi.test.txt; do
  step kl_$t $PY $H/kl_mlx.py --ref $Q/bf16 --model $O/gptq-86 --model $O/gptq-84 --model $O/gptq-64 --model $O/rtn-84 --text $Q/data/$t
  grep "KL " $L/m_kl_$t.log; done
du -sm $O/*; say AION_MLX_DONE
