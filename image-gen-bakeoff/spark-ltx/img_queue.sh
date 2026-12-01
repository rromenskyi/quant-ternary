#!/bin/bash
# On the Spark host: after the LTX eval, build Ming's bf16 0.2 encoder, convert the
# image models with f32 norms, then measure them against bf16 (one job at a time).
cd ~/comfy-ltx
IMG=nvcr.io/nvidia/pytorch:26.10-py3
RUN="docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e PATH=/tmp/.local/bin:/usr/local/bin:/usr/bin:/bin -v $HOME/comfy-ltx:/w -w /w"
until grep -q LTX_EVAL_DONE ltx_eval_nf.log 2>/dev/null && grep -q MING_SRC_DONE ming_src.log; do sleep 30; done
rm -f hf/token
$RUN --memory=60g $IMG bash -c "pip install -q --user safetensors 2>/dev/null; cd /w/ming-src && python /w/ming_te_02.py --comfy01 comfy/text_encoders/ming_image_0.1_ling_mini_2.0_bf16.safetensors --v01 v01 --v02 v02 --out /w/models/text_encoders/ming_image_0.2_ling_mini_2.0_bf16.safetensors" > ming_te.log 2>&1
grep -q MING_TE_DONE ming_te.log && rm -rf ming-src/comfy ming-src/v01 ming-src/v02/connector
$RUN --memory=48g $IMG bash /w/img_convert.sh > img_convert.log 2>&1
$RUN --memory=100g $IMG bash -c "pip install -q --user lpips scikit-image 2>/dev/null; cd /w/img-eval && python eval_sdcpp.py --sd /w/sdcpp/build/bin/sd-cli --config builds_spark.json --prompts prompts.json --out /w/img-eval/out --n 6" > img_eval.log 2>&1
echo IMG_QUEUE_DONE >> img_eval.log
