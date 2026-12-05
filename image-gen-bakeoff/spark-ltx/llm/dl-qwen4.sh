export PATH=/tmp/.local/bin:$PATH HF_HOME=/tmp/hfhome
pip install -q --user huggingface_hub hf_xet 2>/dev/null
D=/m/qwen4
mkdir -p $D
for i in 1 2 3 4 5; do
  hf download ggml-org/Qwen4-35B-A3B-GGUF --include "Qwen4-35B-A3B-Q8_0-*" --include "mmproj-Qwen4-35B-A3B-Q8_0.gguf" --include "mtp-Qwen4-35B-A3B-Q8_0.gguf" --local-dir $D >/dev/null 2>$D/dl.err &&
  { echo QWEN4_DL_DONE; du -sh $D; ls -la $D; exit 0; }
  echo "try $i failed: $(tail -1 $D/dl.err)"; sleep 60
done
echo QWEN4_DL_FAILED
