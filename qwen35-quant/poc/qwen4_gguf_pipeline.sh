#!/usr/bin/env bash
# GGUF build of Qwen4-35B-A3B (qwen4_moe -> llama.cpp's qwen4exp): text model, vision mmproj and
# the MTP sidecar, with our own imatrix (general + code text) and a mixed recipe that follows the
# MLX GPTQ split (attention 8 bits, linear attention / shared expert 6, routed experts 4/5).
#
# Runs inside ghcr.io/ggml-org/llama.cpp:full-cuda (convert_hf_to_gguf.py and every tool), with
# the work dir mounted at $Q (bf16/ = the HF snapshot). On the DGX Spark:
#   docker run --rm --gpus all --user 1001:1003 --memory 100g -v /srv/spark/quant/qwen4:/q \
#     -v $PWD:/poc:ro --entrypoint bash ghcr.io/ggml-org/llama.cpp:full-cuda /poc/qwen4_gguf_pipeline.sh
# Every step is skipped when its output exists; delete an output to redo it.
set -euo pipefail
Q="${Q:-/q}"
SRC="$Q/bf16"
OUT="$Q/gguf"
APP="${APP:-/app}"
NAME="${NAME:-Qwen4-35B-A3B}"
CALIB="$Q/calib.txt"
WIKI="${WIKI:-$Q/data/wiki.test.raw}"
CODE="${CODE:-$Q/data/code.test.txt}"
PPL_CHUNKS="${PPL_CHUNKS:-40}"
mkdir -p "$OUT" "$Q/logs"
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$Q/logs/pipeline.log"; }
step() { local name="$1" out="$2"; shift 2
  if [ -s "$out" ]; then log "SKIP $name ($out)"; return; fi
  log "START $name"; "$@" > "$Q/logs/$name.log" 2>&1 || { log "FAIL $name (logs/$name.log)"; exit 1; }
  log "DONE $name"; }

# --- python deps: the image's transformers predates Qwen4's tokenizer (TokenizersBackend, tiktoken) ---
export PYTHONUSERBASE="$Q/pyuser" PATH="$Q/pyuser/bin:$PATH"
if ! python3 -c "import tiktoken, transformers, sys; v = tuple(int(x) for x in transformers.__version__.split('.')[:2]); sys.exit(v < (5, 26))" 2>/dev/null; then
  log "pip: transformers>=5.26 tiktoken"
  python3 -m pip install -q --user --break-system-packages 'transformers>=5.26' tiktoken >> "$Q/logs/pip.log" 2>&1
fi

# --- convert ------------------------------------------------------------------------------------
step convert_text "$OUT/$NAME-BF16.gguf" python3 "$APP/convert_hf_to_gguf.py" "$SRC" --outtype bf16 \
  --outfile "$OUT/$NAME-BF16.gguf" --no-mtp --model-name "$NAME"
step convert_mtp "$OUT/mtp-$NAME-BF16.gguf" python3 "$APP/convert_hf_to_gguf.py" "$SRC" --outtype bf16 \
  --outfile "$OUT/mtp-$NAME-BF16.gguf" --mtp --model-name "$NAME"
step convert_mmproj "$OUT/mmproj-$NAME-F16.gguf" python3 "$APP/convert_hf_to_gguf.py" "$SRC" --outtype f16 \
  --outfile "$OUT/mmproj-$NAME-F16.gguf" --mmproj --model-name "$NAME"

# --- a Q8_0 to compute the imatrix and the reference perplexity on (bf16 needs ~73 GB resident) ---
# n-gram tables (per_layer_token_embd, 41 GB bf16) are read lazily from disk either way.
step q8_0 "$OUT/$NAME-Q8_0.gguf" "$APP/llama-quantize" "$OUT/$NAME-BF16.gguf" "$OUT/$NAME-Q8_0.gguf" Q8_0

# --- imatrix: general text (bartowski's calibration_datav3) + Python code -----------------------
if [ ! -s "$CALIB" ]; then
  log "calibration text"
  python3 - "$CALIB" <<'PY'
import sys, urllib.request, pathlib, sysconfig
out = pathlib.Path(sys.argv[1])
gen = urllib.request.urlopen(urllib.request.Request(
    "https://gist.githubusercontent.com/bartowski1182/eb213dccb3571f863da82e99418f81e8/raw/calibration_datav3.txt",
    headers={"User-Agent": "quant-pipeline"})).read().decode("utf-8", "ignore")
# Code: site-packages sources (not the stdlib, which is the held-out code test set).
roots = [pathlib.Path(p) for p in sys.path if p.endswith(("site-packages", "dist-packages"))]
code, size = [], 0
for p in sorted(f for r in roots if r.exists() for f in r.rglob("*.py")):
    t = p.read_text(encoding="utf-8", errors="ignore")
    if len(t) > 2000:
        code.append(t); size += len(t)
    if size > 1_500_000:
        break
out.write_text(gen + "\n\n" + "\n\n".join(code), encoding="utf-8")
print(len(gen), size)
PY
fi
step imatrix "$OUT/imatrix-$NAME.gguf" "$APP/llama-imatrix" -m "$OUT/$NAME-Q8_0.gguf" -f "$CALIB" \
  -o "$OUT/imatrix-$NAME.gguf" -ngl 99 -c 512 -b 512 --chunks 400 -fa on

# --- the recipes -----------------------------------------------------------------------------------
# Common: what ggml-org keeps high (hyper-connections, delta-rule gates, PLE conv bf16; embeddings,
# output, PLE projections Q8_0; n-gram tables iq4_nl), then ours: attention Q8_0, linear attention
# and shared expert Q6_K, routed experts by variant.
COMMON=(--tensor-type per_layer_token_embd.weight=iq4_nl --tensor-type token_embd.weight=q8_0
        --tensor-type '^output.weight=q8_0' --tensor-type hc_=bf16 --tensor-type ssm_beta_alpha=bf16
        --tensor-type ple_conv1d=bf16 --tensor-type ple_=q8_0 --tensor-type attn_=q8_0
        --tensor-type ssm_=q6_k --tensor-type shexp=q6_k)
quant() { local tag="$1" base="$2"; shift 2
  step "quant_$tag" "$OUT/$NAME-$tag.gguf" "$APP/llama-quantize" --imatrix "$OUT/imatrix-$NAME.gguf" --pure \
    "${COMMON[@]}" "$@" "$OUT/$NAME-BF16.gguf" "$OUT/$NAME-$tag.gguf" "$base"; }
# jang: experts gate/up Q4_K, down Q5_K (down is the more sensitive half)
quant jang Q4_K --tensor-type ffn_gate_exps=q4_k --tensor-type ffn_up_exps=q4_k --tensor-type ffn_down_exps=q5_k
# small: experts gate/up IQ3_S, down Q4_K, for 24-32 GB machines
quant small IQ3_S --tensor-type ffn_gate_exps=iq3_s --tensor-type ffn_up_exps=iq3_s --tensor-type ffn_down_exps=q4_k
step mtp_q8_0 "$OUT/mtp-$NAME-Q8_0.gguf" "$APP/llama-quantize" "$OUT/mtp-$NAME-BF16.gguf" "$OUT/mtp-$NAME-Q8_0.gguf" Q8_0
step mmproj_q8_0 "$OUT/mmproj-$NAME-Q8_0.gguf" python3 "$APP/convert_hf_to_gguf.py" "$SRC" --outtype q8_0 \
  --outfile "$OUT/mmproj-$NAME-Q8_0.gguf" --mmproj --model-name "$NAME"

# --- perplexity: Q8_0 (reference), jang, small on the same text and code as the MLX build --------
for tag in Q8_0 jang small; do
  for set in wiki code; do
    f="$WIKI"; [ "$set" = code ] && f="$CODE"
    [ -s "$f" ] || { log "SKIP ppl_${tag}_$set (no $f)"; continue; }
    step "ppl_${tag}_$set" "$Q/logs/ppl_${tag}_$set.done" bash -c \
      "'$APP/llama-perplexity' -m '$OUT/$NAME-$tag.gguf' -f '$f' -ngl 99 -c 512 -b 512 --chunks $PPL_CHUNKS -fa on \
        && grep -h 'Final estimate' '$Q/logs/ppl_${tag}_$set.log' > '$Q/logs/ppl_${tag}_$set.done'"
  done
done
grep -H "Final estimate" "$Q"/logs/ppl_*.done 2>/dev/null | tee -a "$Q/logs/pipeline.log" || true
log "QWEN4_GGUF_DONE"
