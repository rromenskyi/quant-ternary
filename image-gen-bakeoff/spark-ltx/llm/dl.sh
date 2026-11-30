export PATH=/tmp/.local/bin:$PATH HF_HOME=/tmp/hfhome
pip install -q --user huggingface_hub hf_xet 2>/dev/null
R=ggml-org/gemma-4-26B-A4B-it-GGUF
for f in mmproj-gemma-4-26B-A4B-it-BF16.gguf mtp-gemma-4-26B-A4B-it-Q8_0.gguf gemma-4-26B-A4B-it-Q8_0.gguf; do
  [ -s /m/$f ] && continue
  for i in 1 2 3; do hf download $R $f --local-dir /m/.dl >/dev/null 2>/m/dl.err && mv /m/.dl/$f /m/$f && break; sleep 30; done
  [ -s /m/$f ] && echo "OK $(du -h /m/$f | cut -f1) $f" || { echo "FAIL $f"; tail -2 /m/dl.err; }
done
rm -rf /m/.dl; echo GEMMA_DL_DONE
