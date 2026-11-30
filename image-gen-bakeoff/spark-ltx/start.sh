#!/bin/bash
# runs inside nvcr.io/nvidia/pytorch: ComfyUI from /w/ComfyUI, everything else under /w
set -e
cd /w/ComfyUI
if [ ! -x /w/venv/bin/python ]; then
  python -m venv --system-site-packages /w/venv
  grep -viE "^(torch|torchvision|torchaudio)([<>=~ ]|$)" requirements.txt > /w/req-notorch.txt
  /w/venv/bin/pip install -q -r /w/req-notorch.txt
fi
exec /w/venv/bin/python main.py --listen 0.0.0.0 --port 8188 --base-directory /w --reserve-vram 24 ${COMFY_ARGS}
