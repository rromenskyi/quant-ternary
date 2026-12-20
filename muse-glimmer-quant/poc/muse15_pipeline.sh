#!/usr/bin/env bash
# Muse Glimmer 1.5 30B -> MLX (lossless repack of Meta's QAD INT4) + GGUF extras,
# on a CUDA pod (A100 80 GB, ~190 GB RAM, ~300 GB disk). Every step skips
# when its output exists; logs in $W/logs.
#
#   W=/workspace bash muse15_pipeline.sh
#
# Needs: /workspace/mlx-lm = ipsupport-llc/mlx-lm with the Glimmer 1.5 vision
# fix and the DFlash sliding-window rollback (pip install -e), mlx[cuda],
# torch, transformers, gguf; llama.cpp master built with CUDA in $W/llama.cpp.
set -euo pipefail
W="${W:-/workspace}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="$W/llama.cpp/build/bin"
M="$W/m"; O="$W/out"; L="$W/logs"
mkdir -p "$M" "$O" "$L"
export HF_HOME="$W/hf" HF_HUB_ENABLE_HF_TRANSFER=1

step () { echo "== $(date -u +%T) $1"; }

# --- downloads (~95 GB) --------------------------------------------------------
for r in Muse-Glimmer-1.5-30B-INT4 Muse-Glimmer-1.5-30B-INT4-assistant Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B; do
  d="$M/$(echo "$r" | sed 's/Muse-Glimmer-1.5-30B//; s/^-//; s/^$/bf16/' | tr 'A-Z' 'a-z')"
  [ -f "$d/.done" ] || { step "download $r"; hf download "meta-models/$r" --local-dir "$d" > "$L/dl-$r.log" 2>&1 && touch "$d/.done"; }
done
# -> $M/int4, $M/int4-assistant, $M/gguf, $M/bf16

# --- eval data -------------------------------------------------------------------
[ -s "$W/data/wiki.test.raw" ] || python3 "$HERE/../../qwen35-quant/poc/make_data.py" "$W/data"

# --- MLX: QAD INT4 text repacked (bf16 scales, gs 128), BF16 tower 8-bit gs 64 ---
MLX="$O/Muse-Glimmer-1.5-30B-mlx"
[ -f "$MLX/config.json" ] || { step "MLX repack"; python3 "$HERE/int4_to_mlx.py" --int4 "$M/int4" --bf16 "$M/bf16" \
    --out "$MLX" --scale-dtype bfloat16 --group-size 128 --vision bf16 --vision-bits 8 --vision-group-size 64 > "$L/mlx.log" 2>&1; }
DRAFT="$O/Muse-Glimmer-1.5-30B-mlx-dflash"
[ -f "$DRAFT/config.json" ] || { step "MLX drafter"; python3 "$HERE/int4_to_mlx.py" --drafter "$M/int4-assistant" \
    --drafter-out "$DRAFT" --scale-dtype bfloat16 --group-size 128 > "$L/mlx-drafter.log" 2>&1; }

# --- MLX reference (dense bf16 = Meta's dequant formula) and KL -----------------------
[ -f "$O/mlx-dense/config.json" ] || { step "dense reference"; python3 "$HERE/int4_to_mlx.py" --int4 "$M/int4" --out "$O/mlx-dense" --dense --vision none > "$L/dense.log" 2>&1; }
[ -f "$O/kl-mlx.json" ] || { step "MLX KL"; python3 "$HERE/kl_mlx.py" --ref "$O/mlx-dense" --cand "$MLX" \
    --wikitext "$W/data/wiki.test.raw" --code "$W/data/code.test.txt" --n 16 --out "$O/kl-mlx.json" > "$L/kl-mlx.log" 2>&1; }

# --- vision checks (feature cosine vs the bf16 tower, answers) ------------------------
[ -f "$O/vis.json" ] || { step "vision check"; python3 "$HERE/vis_check.py" --mlx "$MLX" --bf16 "$M/bf16" \
    --images "$W"/img/* --out "$O/vis.json" > "$L/vis.log" 2>&1; }

# --- GGUF extras: mmproj Q8_0 from the BF16 tower, smaller text builds ----------------
DENSE_HF="$M/int4-dense"
[ -f "$DENSE_HF/config.json" ] || { step "dense HF"; python3 "$HERE/int4_to_hf_dense.py" --int4 "$M/int4" --bf16 "$M/bf16" --out "$DENSE_HF" --vision bf16 > "$L/hf-dense.log" 2>&1; }
MMPROJ="$O/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
[ -f "$MMPROJ" ] || { step "mmproj"; (cd "$W/llama.cpp" && python3 convert_hf_to_gguf.py "$DENSE_HF" --mmproj --outtype q8_0 --outfile "$MMPROJ") > "$L/mmproj.log" 2>&1; }
SRC="$M/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
IM="$O/glimmer15.imatrix"
# Calibration: wikitext-2 train and code interleaved in 4 KB pieces, so the
# 200 chunks hold both. (The published imatrix was built from wikitext
# followed by code: its 200 chunks were wikitext only.)
[ -s "$IM" ] || { step "imatrix"; python3 - "$W/data/wiki.train.raw" "$W/data/code.txt" "$W/data/calib-mixed.txt" <<'PY'
import sys
w, c = (open(p, encoding="utf-8", errors="ignore").read() for p in sys.argv[1:3])
out, i = [], 0
while i < max(len(w), len(c)):
    out += [w[i:i + 4096], c[i:i + 4096]]; i += 4096
open(sys.argv[3], "w").write("".join(out))
PY
    "$B/llama-imatrix" -m "$SRC" -f "$W/data/calib-mixed.txt" -o "$IM.tmp" -ngl 99 -c 1024 --chunks 200 > "$L/imatrix.log" 2>&1 && mv "$IM.tmp" "$IM"; }
# Meta's Q4_K tensors are the QAD weights exactly: --pure Q4_K keeps them byte for
# byte, only the --tensor-type overrides are requantized (from those weights).
mk () { local name=$1; shift; [ -s "$O/$name.gguf" ] || { step "quantize $name";
    "$B/llama-quantize" --allow-requantize --pure --imatrix "$IM" "$@" "$SRC" "$O/$name.gguf.tmp" Q4_K 120 > "$L/q-$name.log" 2>&1 \
    && mv "$O/$name.gguf.tmp" "$O/$name.gguf"; }; }
mk small-iq3s-upgate --tensor-type ffn_up=iq3_s --tensor-type ffn_gate=iq3_s
mk small-iq3s-mlp    --tensor-type ffn_up=iq3_s --tensor-type ffn_gate=iq3_s --tensor-type ffn_down=iq3_s
mk small-iq3xxs-mlp  --tensor-type ffn_up=iq3_xxs --tensor-type ffn_gate=iq3_xxs --tensor-type ffn_down=iq3_s
for s in wiki code; do
  f=$([ $s = wiki ] && echo wiki.test.raw || echo code.test.txt)
  [ -s "$O/kl-base-$s.dat" ] || { "$B/llama-perplexity" -m "$SRC" -f "$W/data/$f" -ngl 99 -c 1024 --chunks 40 -fa on --kl-divergence-base "$O/kl-base-$s.dat.tmp" > "$L/klbase-$s.log" 2>&1 && mv "$O/kl-base-$s.dat.tmp" "$O/kl-base-$s.dat"; }
done
for v in small-iq3s-upgate small-iq3s-mlp small-iq3xxs-mlp; do for s in wiki code; do
  grep -qs "Same top" "$L/kl-$v-$s.log" || "$B/llama-perplexity" -m "$O/$v.gguf" -ngl 99 -c 1024 --chunks 40 -fa on \
      --kl-divergence-base "$O/kl-base-$s.dat" --kl-divergence > "$L/kl-$v-$s.log" 2>&1
done; done
step done
