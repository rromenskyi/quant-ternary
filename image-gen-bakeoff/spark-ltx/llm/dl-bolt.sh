export PATH=/tmp/.local/bin:$PATH HF_HOME=/tmp/hfhome
pip install -q --user huggingface_hub hf_xet 2>/dev/null
D=/m/bolt74
mkdir -p $D
for i in 1 2 3 4 5; do
  hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF --include "*.gguf" --local-dir $D >/dev/null 2>$D/dl.err &&
  hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF --include "*.gguf" --local-dir $D >/dev/null 2>>$D/dl.err &&
  { echo BOLT_DL_DONE; du -sh $D; ls -la $D; exit 0; }
  echo "try $i failed: $(tail -1 $D/dl.err)"; sleep 60
done
echo BOLT_DL_FAILED
