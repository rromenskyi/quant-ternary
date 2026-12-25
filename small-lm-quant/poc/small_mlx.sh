#!/usr/bin/env bash
# Small dense chat model -> MLX:  N=MiniCPM5-2B [REFPY=python with an older transformers] bash small_mlx.sh
# Checks mlx-lm against Transformers, GPTQ, three builds and a plain-rounding one, KL.
set -Eeuo pipefail
Q=/q/${N:?}; L=$Q/logs; PY=/q/venv/bin/python; REFPY=${REFPY:-$PY}; H=/q/poc; D=/q/data; mkdir -p $L; O=$Q/mlx; export HOME=/tmp USER=q
[ -f /q/env.sh ] && . /q/env.sh  # CUDA_HOME for the headers MLX compiles its kernels with
say () { echo "$(date +%T) $*"; }; trap 'say SMALL_MLX_FAILED line $LINENO' ERR
step () { local n=$1; shift; [ -f $L/m_$n.done ] && return 0; say $n; "$@" > $L/m_$n.log 2>&1; touch $L/m_$n.done; }
step port $PY $H/check_port.py $Q/bf16 $D/wiki.test.raw; grep KL $L/m_port.log
step gptq $REFPY $H/gptq_small.py --model $Q/bf16 --work $Q/gptq --calib $D/calib-mixed.txt --recipe attn=8,mlp=6 --recipe attn=6,mlp=5 --recipe attn=6,mlp=4
c () { local out=$1 r=$2; shift 2; rm -rf $O/$out; step conv_$out $PY $H/convert_small.py --hf $Q/bf16 --out $O/$out --recipe $r "$@"; }
[ -f $L/m_conv_gptq-86.done ] || c gptq-86 attn=8,mlp=6 --gptq $Q/gptq/attn8-mlp6.safetensors
[ -f $L/m_conv_gptq-65.done ] || c gptq-65 attn=6,mlp=5 --embed-bits 4 --head-bits 6 --gptq $Q/gptq/attn6-mlp5.safetensors
[ -f $L/m_conv_gptq-64.done ] || c gptq-64 attn=6,mlp=4 --embed-bits 4 --head-bits 6 --gptq $Q/gptq/attn6-mlp4.safetensors
[ -f $L/m_conv_rtn-64.done ] || c rtn-64 attn=6,mlp=4 --embed-bits 4 --head-bits 6
# One text at a time: the reference log-probs wait in RAM, up to 7 GB per text.
for t in wiki.test.raw code.test.txt multi.test.txt; do
  step kl_$t $PY $H/kl_mlx.py --ref $Q/bf16 --model $O/gptq-86 --model $O/gptq-65 --model $O/gptq-64 --model $O/rtn-64 --text $D/$t
  grep "KL " $L/m_kl_$t.log; done
du -sm $O/*; say SMALL_MLX_DONE
