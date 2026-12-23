#!/usr/bin/env bash
# Dory 2.0 4B -> MLX, GPTQ builds plus one plain-rounding build for comparison. Runs on the pod.
set -euo pipefail
W="${W:-/workspace}"; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; L="$W/logs"; D="$W/data"
SRC="$W/m/dory2"; G="$W/dory2-gptq"; PY="$W/mlxenv/bin/python"; O="$W/dory2-mlx"
A="attn=8,gdp=6,mlp=4"; B="attn=8,gdp=8,mlp=6"; mkdir -p "$O"
tag () { echo "$1" | tr -d = | tr , -; }
step () { local n=$1; shift; [ -f "$L/d2_$n.done" ] && { echo "skip $n"; return; }
  echo "$(date -u +%T) start $n"; "$@" > "$L/d2_$n.log" 2>&1 || { echo "$(date -u +%T) FAIL $n"; tail -5 "$L/d2_$n.log"; exit 1; }
  touch "$L/d2_$n.done"; echo "$(date -u +%T) done $n"; }
step gptq python3 -u "$HERE/gptq_dory2.py" --model "$SRC" --work "$G" --recipe "$A" --recipe "$B" \
  --calib "$D/wiki.train.raw" --calib "$D/code.txt" --check-text "$D/wiki.test.raw"
for r in "$A" "$B"; do t=$(tag "$r")
  step "convert_$t" "$PY" "$HERE/convert_mlx.py" --hf "$SRC" --out "$O/gptq-$t" --recipe "$r" --gptq "$G/$t.safetensors"; done
step convert_rtn "$PY" "$HERE/convert_mlx.py" --hf "$SRC" --out "$O/rtn-$(tag "$A")" --recipe "$A"
step kl "$PY" "$HERE/kl_mlx.py" --ref "$SRC" --model "$O/gptq-$(tag "$A")" --model "$O/gptq-$(tag "$B")" \
  --model "$O/rtn-$(tag "$A")" --text "$D/wiki.test.raw" --text "$D/code.test.txt" --loops 4,2
grep -h "KL " "$L/d2_kl.log"; du -sh "$O"/*; echo DORY2_MLX_DONE
