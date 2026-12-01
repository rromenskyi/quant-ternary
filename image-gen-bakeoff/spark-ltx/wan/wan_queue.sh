#!/bin/bash
# Host-side queue on the Spark: download, a first conversion + tensor check,
# the rest of the conversions + check, then the evaluation and metrics.
# Every container is memory-capped (unified memory).
cd ~/comfy-ltx
IMG=nvcr.io/nvidia/pytorch:26.10-py3
RUN="docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e PATH=/tmp/.local/bin:/usr/local/bin:/usr/bin:/bin -v $HOME/comfy-ltx:/w -w /w"
L=wan/logs; mkdir -p $L wan/first
cp img-eval/out/flux3_klein/bf16/1961-bunker.png img-eval/out/flux3_klein/bf16/1954-kitchen.png wan/first/
check() { $RUN --memory=16g $IMG bash -c "pip install -q --user gguf 2>/dev/null; python /w/wan/wan_check.py /w/gguf/wan" > $L/check_$1.log 2>&1
  grep -q "QUANTIZED_1D_TOTAL 0" $L/check_$1.log || { echo "WAN_STOP: suspicious quantized tensors ($1)"; exit 1; }; echo "check $1 ok"; }
$RUN --memory=8g $IMG bash /w/wan/wan_dl.sh > $L/dl.log 2>&1; tail -1 $L/dl.log
grep -q FAIL $L/dl.log && { echo "WAN_STOP: download"; exit 1; }
$RUN --memory=48g -e ONLY="umt5-xxl-encoder-q8_0.gguf wan2.2-t2v-a14b-low-noise-q8_0.gguf" $IMG bash /w/wan/wan_convert.sh > $L/convert1.log 2>&1; cat $L/convert1.log
check first
$RUN --memory=48g $IMG bash /w/wan/wan_convert.sh > $L/convert.log 2>&1; grep -c OK $L/convert.log; grep FAIL $L/convert.log
check all
$RUN --memory=90g $IMG bash /w/wan/wan_eval.sh > $L/eval.log 2>&1; tail -3 $L/eval.log
for task in t2v i2v; do $RUN --memory=24g $IMG bash -c "pip install -q --user lpips scikit-image 2>/dev/null; python /w/wan/wan_metrics.py /w/wan-eval/$task" > $L/metrics_$task.log 2>&1; done
echo WAN_QUEUE_DONE
