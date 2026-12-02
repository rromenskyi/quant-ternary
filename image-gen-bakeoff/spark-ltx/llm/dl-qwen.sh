export PATH=/tmp/.local/bin:$PATH HF_HOME=/tmp/hfhome
pip install -q --user huggingface_hub hf_xet 2>/dev/null
R=ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF
for i in 1 2 3 4 5; do
  hf download $R --include "IQ3_S/*" --include "mmproj-*" --local-dir /m/qwen38 >/dev/null 2>/m/qwen38/dl.err && { echo QWEN_DL_DONE; du -sh /m/qwen38; exit 0; }
  echo "try $i failed: $(tail -1 /m/qwen38/dl.err)"; sleep 60
done
echo QWEN_DL_FAILED
