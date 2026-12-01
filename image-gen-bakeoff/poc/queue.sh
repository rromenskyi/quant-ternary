#!/bin/bash
# images first (FLUX.3 after HiDream/Z-Image), then videos
cd /workspace/bakeoff
p=$(pgrep -f "run_images.py.*hidream_o1" | head -1)
while [ -n "$p" ] && kill -0 $p 2>/dev/null; do sleep 10; done
python3 run_images.py --prompts prompts.json --out images --variants hidream_o1,zimage_turbo,flux3_distilled,flux3_base || echo "QUEUE_FAIL images"
python3 run_videos.py --prompts prompts.json --out videos --variants ltx25,wan22 || echo "QUEUE_FAIL videos"
echo QUEUE_DONE
