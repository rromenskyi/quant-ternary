#!/usr/bin/env bash
# End-to-end GPTQ -> MLX (JANG) pipeline for Qwen3.5-family checkpoints,
# dense (qwen3_5) or mixture-of-experts (qwen3_5_moe), vision kept. Runs on
# a rented CUDA pod: calibration needs torch + CUDA, and the MLX conversion
# and checks run on the same pod via mlx[cuda] (no checkpoint round-trip
# through a Mac). Every step is resumable: re-run after an interruption and
# finished steps are skipped (calibration resumes at the next layer).
#
#   VARIANT=ornith-35b SETUP=1 ./qwen35_mlx_pipeline.sh   # deps, build, check
#   VARIANT=ornith-35b PUBLISH=1 ./qwen35_mlx_pipeline.sh # ... and upload to HF
#
# Steps (-> $LOG_DIR/qwen35_<step>.log, status lines in $LOG_DIR/pipeline.log,
# shown by gemma4-quant/poc/pipeline_dashboard.py):
#   setup       pip deps (SETUP=1 only)
#   data        wikitext-2 (calibration + test) and a Python code corpus
#   download    HF snapshot of the bf16 checkpoint
#   reference   HF bf16 perplexity + vision features (hf_reference.py)
#   calibrate   GPTQ, layer by layer (gptq_qwen35.py)
#   assemble    the source checkpoint with the calibrated decoder swapped in
#   convert     MLX at the recipe's bits, then GPTQ's exact codes (convert_mlx.py)
#   check       vision vs HF, an image question, perplexity, MTP acceptance (check_mlx.py)
#   card        model card copied in LAST
#   publish     hf upload (PUBLISH=1 only)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../gemma4-quant/poc/pipeline_lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VARIANT="${VARIANT:-ornith-35b}"
GROUP_SIZE="${GROUP_SIZE:-64}"
EMBED_BITS="${EMBED_BITS:-8}"
HEAD_BITS="${HEAD_BITS:-8}"
VISION_BITS_DEFAULT=8
TABLE_BITS="${TABLE_BITS:-4}"   # Qwen4's n-gram embedding tables (PLE): RTN, a lookup
CALIB_CHUNKS="${CALIB_CHUNKS:-128}"
# The MTP head's bits, joined to RECIPE ("mtp=4", or per component:
# mtp_fc, mtp_attn, mtp_mlp / mtp_shared, mtp_experts_gate_up / _down).
# Empty: no head. It goes to model-mtp.safetensors, a file an installed
# model can get alone.
MTP_DEFAULT="mtp=4"
TRANSFORMERS_SPEC_DEFAULT="transformers>=5.8"
MLX_LM_REF="${MLX_LM_REF:-main}"   # ipsupport-llc/mlx-lm ref (qwen3_5 / qwen3_5_moe vision)

case "$VARIANT" in
  ornith-35b)
    MODEL_ID="${MODEL_ID:-ornith-ai/Ornith-1.5-35B-A3B}"
    RECIPE="${RECIPE:-attn=8,linear=6,shared=6,experts=3}"
    HF_REPO="${HF_REPO:-roman220220/Ornith-1.5-35B-A3B-gptq-mlx-jang}"
    MAX_PPL_RATIO="${MAX_PPL_RATIO:-1.2}"   # 3-bit experts: code +15 % (the card says so)
    ;;
  ornith-35b-small)
    # Smaller: the routed experts' gate / up at 2 bits, down at 3.
    MODEL_ID="${MODEL_ID:-ornith-ai/Ornith-1.5-35B-A3B}"
    RECIPE="${RECIPE:-attn=8,linear=6,shared=6,experts_gate_up=2,experts_down=3}"
    HF_REPO="${HF_REPO:-roman220220/Ornith-1.5-35B-A3B-gptq-mlx-jang-small}"
    MAX_PPL_RATIO="${MAX_PPL_RATIO:-1.5}"   # an extreme quant: the card says how much worse
    ;;
  frognano-4b)
    MODEL_ID="${MODEL_ID:-microsoft/FrogNano-4B-2609}"
    RECIPE="${RECIPE:-attn=8,linear=6,mlp=4}"
    HF_REPO="${HF_REPO:-roman220220/FrogNano-4B-2609-gptq-mlx-jang}"
    ;;
  frognano-4b-ipsupport-code)
    # FrogNano with the ipsupport-code LoRA merged in (lora/merge_lora.py):
    # MODEL_ID is that local checkpoint.
    MODEL_ID="${MODEL_ID:?set MODEL_ID to the merged checkpoint (lora/merge_lora.py)}"
    RECIPE="${RECIPE:-attn=8,linear=6,mlp=4}"
    HF_REPO="${HF_REPO:-roman220220/FrogNano-4B-2609-gptq-mlx-jang-ipsupport-code-lora}"
    ;;
  qwen4-35b)
    # Qwen4 MoE: hyper-connections and the n-gram tables outside GPTQ (bf16 / TABLE_BITS);
    # the QSA indexer with attn, the PLE projections as ple. The vision tower 8-bit as for
    # Ornith (position embedding bf16). The MTP head isn't a pipeline step here (convert_mlx.py
    # knows Qwen3.5's head only): qwen4_mtp_head.py adds it to the built model (RUNBOOK §9).
    MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B}"
    RECIPE="${RECIPE:-attn=8,linear=6,shared=6,ple=8,experts=4}"
    HF_REPO="${HF_REPO:-roman220220/Qwen4-35B-A3B-gptq-mlx-jang}"
    MTP_DEFAULT=""
    TRANSFORMERS_SPEC_DEFAULT="transformers>=5.26"   # first release with qwen4_moe
    # Qwen ships the chat format as Python (encoding_qwen4.py); this is the Jinja version
    # llama.cpp's converter embeds (the same text mlx-community ships).
    CHAT_TEMPLATE="${CHAT_TEMPLATE:-$HERE/templates/qwen4-chat_template.jinja}"
    MAX_PPL_RATIO="${MAX_PPL_RATIO:-1.15}"
    ;;
  *) echo "VARIANT must be ornith-35b, ornith-35b-small, frognano-4b, frognano-4b-ipsupport-code or qwen4-35b (or add a preset)" >&2; exit 2 ;;
esac
MTP="${MTP-$MTP_DEFAULT}"
VISION_BITS="${VISION_BITS:-$VISION_BITS_DEFAULT}"
TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-$TRANSFORMERS_SPEC_DEFAULT}"
NAME="${HF_REPO#*/}"
CARD="${CARD:-$HERE/../cards/$NAME.md}"
DATA="$WORK/data"
MAX_PPL_RATIO="${MAX_PPL_RATIO:-1.10}"
CHECK_JSON="$WORK/check-$VARIANT.json"
REF="$WORK/ref-${MODEL_ID##*/}"   # per model: variants of one model share it
case ",$(printf %s "$RECIPE" | tr -d '[:space:]')," in *,mtp*) echo "RECIPE has mtp* keys: the head's bits go in MTP" >&2; exit 2 ;; esac
LAYER_RECIPE="$RECIPE"
RECIPE="$RECIPE${MTP:+,$MTP}"
GPTQ="$WORK/gptq-$VARIANT"
ONGRID="$WORK/ongrid-$VARIANT"
OUT_DIR="${OUT_DIR:-$WORK/$NAME}"
export HF_HOME="${HF_HOME:-$WORK/hf}"
# transformers >= 5.26 pulls activation kernels from the Hub (kernels-community/*) and refuses
# them without a trust decision; the plain torch layers are what the reference should use anyway.
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"

pipeline_init qwen35 "VARIANT=$VARIANT MODEL_ID=$MODEL_ID RECIPE=$RECIPE OUT_DIR=$OUT_DIR"

# mlx[cuda] brings its own NCCL into the venv, and the image's torch then
# fails to load (undefined ncclCommWindowRegister) wherever transformers
# imports it -- mlx_lm does. The MLX steps preload the NCCL next to torch.
TORCH_NCCL="$(python3 -c 'import importlib.util, pathlib; t = pathlib.Path(importlib.util.find_spec("torch").origin).parents[1]; print(next(iter(sorted((t / "nvidia" / "nccl" / "lib").glob("libnccl.so*"))), ""))' 2>/dev/null || true)"
mlx_env () { if [ -n "$TORCH_NCCL" ]; then env LD_PRELOAD="$TORCH_NCCL" "$@"; else "$@"; fi; }

# --- setup -------------------------------------------------------------------
if [ "${SETUP:-0}" = 1 ]; then
  run_step setup "pip deps" bash -c "
    pip install --quiet '$TRANSFORMERS_SPEC' accelerate safetensors huggingface_hub hf_transfer pillow numpy pandas pyarrow &&
    { python3 -c 'import torchvision' 2>/dev/null || pip install --quiet --no-deps \
        \"torchvision==\$(python3 -c 'import torch; m=int(torch.__version__.split(\".\")[1]); print(f\"0.{m + 15}.*\")')\" \
        --index-url https://download.pytorch.org/whl/cu128; python3 -c 'import torchvision' 2>/dev/null \
        || { pip uninstall -y -q torchvision; echo 'no torchvision: numpy image preprocessing'; }; } &&
    pip install --quiet --upgrade 'mlx[cuda]' &&
    pip install --quiet --force-reinstall --no-deps 'git+https://github.com/ipsupport-llc/mlx-lm.git@$MLX_LM_REF' &&
    pip install --quiet jinja2 protobuf sentencepiece tiktoken"
else
  skip_step setup "SETUP!=1"
fi

# --- data --------------------------------------------------------------------
if [ -s "$DATA/wiki.train.raw" ] && [ -s "$DATA/wiki.test.raw" ] && [ -s "$DATA/code.txt" ] && [ -s "$DATA/code.test.txt" ]; then
  skip_step data "already in $DATA"
else
  run_step data "wikitext-2 + Python code corpus" python3 - "$DATA" <<'PY'
import sys, pathlib, urllib.request, zipfile, io, sysconfig, transformers, torch
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
# Held-out code for the code perplexity: the Python standard library (no
# test suites), which the calibration corpus below doesn't contain.
std = pathlib.Path(sysconfig.get_paths()["stdlib"])
test = [p for p in sorted(std.rglob("*.py")) if not {"test", "tests", "idlelib", "site-packages", "dist-packages"} & set(p.parts)]
(out / "code.test.txt").write_text("\n\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in test), encoding="utf-8")
for split in ("train", "test"):
    if (out / f"wiki.{split}.raw").exists():
        continue
    url = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    import pandas as pd
    df = pd.read_parquet(io.BytesIO(urllib.request.urlopen(url).read()))
    (out / f"wiki.{split}.raw").write_text("".join(df["text"]), encoding="utf-8")
# Code calibration: the installed libraries' own Python sources (a fixed,
# license-clean corpus that is on every pod), sorted for a stable order.
files = sorted(p for root in (transformers.__path__[0], torch.__path__[0]) for p in pathlib.Path(root).rglob("*.py"))
text, size = [], 0
for p in files:
    t = p.read_text(encoding="utf-8", errors="ignore")
    if len(t) > 2000:
        text.append(t); size += len(t)
    if size > 40_000_000:
        break
(out / "code.txt").write_text("\n\n".join(text), encoding="utf-8")
print({f.name: f.stat().st_size for f in out.iterdir()})
PY
fi

# --- download ----------------------------------------------------------------
_PIPE_CUR=download; _pipe_mark START download "$MODEL_ID"
SNAPSHOT="$(HF_HUB_ENABLE_HF_TRANSFER=1 hf_snapshot "$MODEL_ID")"
_pipe_mark DONE download "$SNAPSHOT"; _PIPE_CUR=""
echo "checkpoint: $SNAPSHOT"

# --- reference -----------------------------------------------------------------
if [ -s "$REF/ref.json" ] && grep -q ppl_bf16_code "$REF/ref.json"; then
  skip_step reference "$REF/ref.json has both perplexities"
else
  run_step reference "HF bf16 perplexity (text, code) + vision features" \
    python3 "$HERE/hf_reference.py" --model "$SNAPSHOT" --out "$REF" --wikitext "$DATA/wiki.test.raw" \
      --code "$DATA/code.test.txt"
fi

# --- calibrate -----------------------------------------------------------------
# Done when every layer is in, made with this recipe, group size and number
# of calibration chunks (gptq_qwen35.py refuses to resume with others).
# The head (MTP) is calibrated after them, with its own recipe in
# layers/mtp.safetensors.
if [ -s "$GPTQ/progress.json" ] && python3 -c "
import json, sys
from safetensors import safe_open
p = json.load(open('$GPTQ/progress.json')); m = p.get('made_with', {})
ok = p['done'] + 1 == p['layers'] and m.get('recipe') == '$LAYER_RECIPE' and m.get('group_size') == $GROUP_SIZE and m.get('calib_chunks') == $CALIB_CHUNKS
head = '$GPTQ/layers/mtp.safetensors'
import os
if not '$MTP' and os.path.exists(head):
    ok = False   # a head this recipe no longer has: the run removes it
if '$MTP':
    try:
        with safe_open(head, 'pt') as f:
            ok = ok and json.loads(f.metadata()['made_with'])['recipe'] == '$MTP'
    except Exception:
        ok = False
sys.exit(not ok)"; then
  skip_step calibrate "all layers in $GPTQ"
else
  run_step calibrate "GPTQ $RECIPE (group $GROUP_SIZE)" \
    python3 "$HERE/gptq_qwen35.py" --model "$SNAPSHOT" --work "$GPTQ" --recipe "$RECIPE" \
      --group-size "$GROUP_SIZE" --calib-chunks "$CALIB_CHUNKS" \
      --calib "wikitext:$DATA/wiki.train.raw" --calib "code:$DATA/code.txt"
fi

# --- assemble ------------------------------------------------------------------
if grep -q ASSEMBLE_DONE "$LOG_DIR/qwen35_assemble.log" 2>/dev/null && [ "$ONGRID/quant_recipe.json" -nt "$GPTQ/progress.json" ] \
   && { [ -z "$MTP" ] || [ "$ONGRID/quant_recipe.json" -nt "$GPTQ/layers/mtp.safetensors" ]; } \
   && { [ -n "$MTP" ] || ! grep -q '"mtp' "$ONGRID/quant_recipe.json"; }; then
  skip_step assemble "$ONGRID newer than the calibration"
else
  run_step assemble "calibrated decoder into $ONGRID" \
    python3 "$HERE/assemble_checkpoint.py" --model "$SNAPSHOT" --work "$GPTQ" --out "$ONGRID"
fi

# --- convert -------------------------------------------------------------------
if grep -q CONVERT_DONE "$LOG_DIR/qwen35_convert.log" 2>/dev/null && [ "$OUT_DIR/quant_recipe.json" -nt "$ONGRID/quant_recipe.json" ]; then
  skip_step convert "$OUT_DIR newer than $ONGRID"
else
  rm -rf "$OUT_DIR"
  run_step convert "MLX at the recipe's bits" \
    mlx_env python3 "$HERE/convert_mlx.py" --hf "$ONGRID" --out "$OUT_DIR" --gptq-work "$GPTQ" \
      --embed-bits "$EMBED_BITS" --head-bits "$HEAD_BITS" --vision-bits "$VISION_BITS" --table-bits "$TABLE_BITS" ${CHAT_TEMPLATE:+--chat-template "$CHAT_TEMPLATE"}
fi

# --- check ---------------------------------------------------------------------
if [ -s "$CHECK_JSON" ] && [ "$CHECK_JSON" -nt "$OUT_DIR/quant_recipe.json" ] \
   && python3 -c "import json,sys; c=json.load(open('$CHECK_JSON')); sys.exit(not (c.get('passed') and 'ppl_code' in c and c.get('max_ppl_ratio')==$MAX_PPL_RATIO and ('mtp_accept' in c or not '$MTP')))"; then
  skip_step check "$CHECK_JSON passed, newer than the model"
else
  run_step check "vision vs HF, image question, perplexity (text, code), MTP acceptance" \
    mlx_env python3 "$HERE/check_mlx.py" --model "$OUT_DIR" --ref "$REF" --wikitext "$DATA/wiki.test.raw" \
      --code "$DATA/code.test.txt" --out "$CHECK_JSON" --max-ppl-ratio "$MAX_PPL_RATIO" ${MTP:+--expect-mtp}
fi

# --- model card (LAST) -----------------------------------------------------------
if [ -f "$CARD" ]; then
  # The card and the banner images it shows (cards_assets/).
  run_step card "copy $(basename "$CARD") -> README.md" bash -c '
    cp "$1" "$2/README.md"
    for img in $(grep -o "[a-z-]*banner\.png" "$1" | sort -u); do cp "$3/$img" "$2/$img"; done
    # A base repo without a LICENSE file: ours (cards/licenses/<name>-LICENSE).
    lic="$(dirname "$1")/licenses/$4-LICENSE"
    if [ -f "$lic" ]; then cp "$lic" "$2/LICENSE"; fi' _ "$CARD" "$OUT_DIR" "$HERE/../../cards_assets" "${MODEL_ID##*/}"
else
  skip_step card "no $CARD yet"
fi

# --- publish -------------------------------------------------------------------
if [ "${PUBLISH:-0}" = 1 ]; then
  [ -f "$OUT_DIR/README.md" ] || { echo "no model card in $OUT_DIR" >&2; exit 1; }
  if [ -n "${PUBLISH_FILES:-}" ]; then
    # Some files only, e.g. the MTP head for an already published model:
    # PUBLISH_FILES="model-mtp.safetensors model.safetensors.index.json README.md"
    for f in $PUBLISH_FILES; do
      run_step publish "hf upload $HF_REPO $f" hf upload "$HF_REPO" "$OUT_DIR/$f" "$f" \
        --commit-message "qwen35_mlx_pipeline.sh VARIANT=$VARIANT: $f"
    done
  else
    run_step publish "hf upload $HF_REPO" hf upload "$HF_REPO" "$OUT_DIR" . --commit-message "qwen35_mlx_pipeline.sh VARIANT=$VARIANT"
  fi
else
  skip_step publish "PUBLISH!=1"
fi

echo "QWEN35_MLX_PIPELINE_DONE $OUT_DIR"
