#!/bin/bash
cd ~/comfy-ltx
IMG=nvcr.io/nvidia/pytorch:26.10-py3
RUN="docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e PATH=/tmp/.local/bin:/usr/local/bin:/usr/bin:/bin -v $HOME/comfy-ltx:/w -w /w"
$RUN --memory=48g $IMG bash /w/img_convert.sh > img_convert.log 2>&1
$RUN --memory=48g $IMG bash -c "pip install -q --user gguf 2>/dev/null; python - <<'PY'
from gguf import GGUFReader
import glob
bad = 0
for f in sorted(glob.glob('/w/gguf/img/*.gguf')):
    q1 = [t.name for t in GGUFReader(f).tensors if len(t.shape) == 1 and t.tensor_type.name not in ('F32', 'F16', 'BF16')]
    bad += len(q1); print(f.split('/')[-1], 'quantized 1-D:', len(q1), q1[:3])
print('QUANTIZED_1D_TOTAL', bad)
PY" > img_check.log 2>&1
grep -q "QUANTIZED_1D_TOTAL 0" img_check.log || { echo "1-D tensors still quantized" >> img_eval.log; echo IMG_QUEUE_DONE >> img_eval.log; exit; }
$RUN --memory=100g $IMG bash -c "pip install -q --user lpips scikit-image 2>/dev/null; cd /w/img-eval && python eval_sdcpp.py --sd /w/sdcpp/build/bin/sd-cli --config builds_spark.json --prompts prompts.json --out /w/img-eval/out --n 6" > img_eval.log 2>&1
echo IMG_QUEUE_DONE >> img_eval.log
