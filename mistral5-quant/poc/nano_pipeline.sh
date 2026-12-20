#!/usr/bin/env bash
# Mistral 5 Nano Preview (NemoChonk Nano 95B-A7B) -> GGUF builds, as published
# in roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix. CUDA pod, A100 80 GB,
# >= 500 GB disk. Each step writes to a temporary name and renames on success,
# so a failed or killed step is redone on the next run.
#
#   W=/workspace bash nano_pipeline.sh
#
# Needs llama.cpp master (NemoChonk support) built with CUDA in $W/llama.cpp,
# python deps: torch, safetensors, gguf, mistral-common[image,audio].
set -euo pipefail
W="${W:-/workspace}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="$W/llama.cpp/build/bin"; M="$W/m/nano"; O="$W/nano-out"; L="$W/logs"; D="$W/data"
mkdir -p "$O" "$L"
BASE="$O/Mistral-5-Nano-bf16-mxfp4.gguf"   # Mistral's weights without loss: experts MXFP4, rest bf16
IM="$O/nano.imatrix"
step () { echo "== $(date -u +%T) $1"; }
# A torch thread per core made the converter ~40x slower on a 128-core pod.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

[ -f "$M/params.json" ] || { step download; hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir "$M"; }
[ -s "$D/wiki.test.raw" ] || python3 "$HERE/../../qwen35-quant/poc/make_data.py" "$D"

if [ ! -s "$BASE" ]; then
  step convert
  (cd "$W/llama.cpp" && python3 convert_hf_to_gguf.py "$M" --mistral-format --outtype bf16 --outfile "$BASE.tmp") > "$L/conv.log" 2>&1
  mv "$BASE.tmp" "$BASE"
fi
MMPROJ="$O/mmproj-Mistral-5-Nano-95B-A7B-Q8_0.gguf"
if [ ! -s "$MMPROJ" ]; then
  step mmproj
  (cd "$W/llama.cpp" && python3 convert_hf_to_gguf.py "$M" --mistral-format --mmproj --outtype q8_0 --outfile "$MMPROJ.tmp") > "$L/mmproj.log" 2>&1
  mv "$MMPROJ.tmp" "$MMPROJ"
fi

# Calibration: wikitext-2 train interleaved with Python code in 4 KB pieces,
# so that the first 200 x 1024 tokens hold both. (The published imatrix came
# from wikitext first, then code: its 200 chunks were wikitext only.)
if [ ! -s "$IM" ]; then
  step imatrix
  python3 - "$D/wiki.train.raw" "$D/code.txt" "$D/calib-mixed.txt" <<'PY'
import sys
w, c = (open(p, encoding="utf-8", errors="ignore").read() for p in sys.argv[1:3])
out, i, j = [], 0, 0
while i < len(w) or j < len(c):
    out += [w[i:i + 4096], c[j:j + 4096]]; i += 4096; j += 4096
open(sys.argv[3], "w").write("".join(out))
PY
  "$B/llama-imatrix" -m "$BASE" -f "$D/calib-mixed.txt" -o "$IM.tmp" -ngl 99 -t 32 -c 1024 --chunks 200 > "$L/imatrix.log" 2>&1
  mv "$IM.tmp" "$IM"
fi

# Everything but the routed experts Q8_0; the experts as given.
build () { local n=$1 t=$2; local f="$O/Mistral-5-Nano-95B-A7B-$n.gguf"; [ -s "$f" ] && return 0
  step "quantize $n"
  "$B/llama-quantize" --allow-requantize --imatrix "$IM" --tensor-type "ffn_up_exps=$t" --tensor-type "ffn_down_exps=$t" \
      "$BASE" "$f.tmp" Q8_0 120 > "$L/q-$n.log" 2>&1
  mv "$f.tmp" "$f"; }
build MXFP4-Q8_0 mxfp4   # copies the MXFP4 experts unchanged
build Q3_K q3_k          # IQ3_S at the same size was far worse on these experts
build Q2_K q2_k          # IQ2_* refuse: the imatrix lacks layer 40's experts

for s in wiki code; do
  f=$([ $s = wiki ] && echo wiki.test.raw || echo code.test.txt)
  [ -s "$O/kl-$s.dat" ] || { "$B/llama-perplexity" -m "$BASE" -f "$D/$f" -ngl 99 -t 32 -c 1024 --chunks 20 -fa on \
      --kl-divergence-base "$O/kl-$s.dat.tmp" > "$L/klbase-$s.log" 2>&1 && mv "$O/kl-$s.dat.tmp" "$O/kl-$s.dat"; }
done
for n in MXFP4-Q8_0 Q3_K Q2_K; do for s in wiki code; do
  log="$L/kl-$n-$s.log"; [ -s "$log" ] && grep -q "Same top" "$log" && continue
  "$B/llama-perplexity" -m "$O/Mistral-5-Nano-95B-A7B-$n.gguf" -ngl 99 -t 32 -c 1024 --chunks 20 -fa on \
      --kl-divergence-base "$O/kl-$s.dat" --kl-divergence > "$log" 2>&1
  echo "$n $s: $(grep -E 'Mean PPL\(Q\)/|Mean    KLD|Same top' "$log" | tr -s ' ' | tr '\n' ' ')"
done; done

# Hugging Face takes files up to 50 GB.
[ -s "$O/split/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf" ] || {
  mkdir -p "$O/split"
  "$B/llama-gguf-split" --split --split-max-size 40G "$O/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf" "$O/split/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0"; }
step done
