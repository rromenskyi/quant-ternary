#!/usr/bin/env bash
# Nemotron-Labs-Cascade-3-30B-A3B -> MLX, GPTQ at the "jang" component recipe. Runs on the pod.
# Each step writes a .done marker; a rerun skips finished steps.
set -euo pipefail
W="${W:-/workspace}"; POC="${POC:-$W/poc}"; L="$W/logs"; D="$W/data"
RECIPE="${RECIPE:-jang-moe5}"   # jang (4/3-bit experts, 17 GB) is the -small build
SRC="$W/m/cascade3"; ONGRID="$W/cascade3-ongrid-$RECIPE"; OUT="$W/cascade3-mlx-$RECIPE"; GS="${GS:-64}"; CHUNKS="${CHUNKS:-32}"
MLXPY="$W/mlxenv/bin/python"; KL="${KL:-$POC/../../dory2-quant/poc/kl_mlx.py}"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 HF_HOME="$W/hf" HF_TOKEN_PATH=/root/.cache/huggingface/token
step () { local n=$1; shift; [ -f "$L/c3_${RECIPE}_$n.done" ] && { echo "skip $n"; return; }
  echo "$(date -u +%T) start $n"; "$@" > "$L/c3_${RECIPE}_$n.log" 2>&1 || { echo "$(date -u +%T) FAIL $n"; tail -5 "$L/c3_${RECIPE}_$n.log"; exit 1; }
  touch "$L/c3_${RECIPE}_$n.done"; echo "$(date -u +%T) done $n"; }
cd "$POC"
step gptq python3 -u gptq_stock_convert.py --model "$SRC" --output "$ONGRID" --wikitext "$D/wiki.train.raw" \
  --extra-calib-file "$D/code.txt" --quant-recipe-mode component --component-recipe "$RECIPE" --group-size "$GS" \
  --calib-chunks "$CHUNKS" --calib-chunk-tokens 512 --moe-subbatch 12 --cpu-threads 16 --experts-implementation grouped_mm
step convert "$MLXPY" -u mlx_convert_recipe.py --hf-path "$ONGRID" --mlx-path "$OUT" --group-size "$GS" \
  --mode component --component-recipe "$RECIPE"
step kl "$MLXPY" "$KL" --ref "$SRC" --model "$OUT" --text "$D/wiki.test.raw" --text "$D/code.test.txt"
grep "KL " "$L/c3_${RECIPE}_kl.log"; echo CASCADE3_MLX_DONE
