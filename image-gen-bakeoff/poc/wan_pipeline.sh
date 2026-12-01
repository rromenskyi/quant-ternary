#!/bin/bash
# Wan 2.2 A14B (t2v, i2v) experts: fp16 -> GGUF with sd.cpp, upload to a private HF repo, free the disk.
SD=/workspace/sdcpp/build/bin/sd-cli
W=/workspace/wan; mkdir -p $W/src $W/out; cd $W
REPO_T2V=roman220220/Wan2.2-T2V-A14B-GGUF
REPO_I2V=roman220220/Wan2.2-I2V-A14B-GGUF
for r in $REPO_T2V $REPO_I2V; do hf repos create $r --private --exist-ok >/dev/null 2>&1 || hf repo create $r --private >/dev/null 2>&1; done
for task in t2v i2v; do
  repo=$([ $task = t2v ] && echo $REPO_T2V || echo $REPO_I2V)
  for noise in high low; do
    src=wan2.2_${task}_${noise}_noise_14B_fp16.safetensors
    hf download Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/diffusion_models/$src --local-dir $W/src >/dev/null 2>&1 || { echo "FAIL download $src"; continue; }
    for t in q8_0 q5_K q4_K; do
      out=$W/out/Wan2.2-${task^^}-A14B-${noise^}Noise-${t}.gguf
      $SD -M convert -m $W/src/split_files/diffusion_models/$src -o $out --type $t > $out.log 2>&1 || { echo "FAIL convert $out"; continue; }
      hf upload $repo $out $(basename $out) --private >/dev/null 2>&1 && echo "UP $(du -h $out | cut -f1) $repo/$(basename $out)" || echo "FAIL upload $out"
      [ $t != q4_K ] && rm -f $out
    done
    rm -f $W/src/split_files/diffusion_models/$src
  done
done
# umt5-xxl text encoder (shared by t2v and i2v)
hf download Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/text_encoders/umt5_xxl_fp16.safetensors --local-dir $W/src >/dev/null 2>&1
for t in q8_0 q5_K; do
  out=$W/out/umt5-xxl-encoder-${t}.gguf
  $SD -M convert -m $W/src/split_files/text_encoders/umt5_xxl_fp16.safetensors -o $out --type $t > $out.log 2>&1 &&
  for r in $REPO_T2V $REPO_I2V; do hf upload $r $out $(basename $out) --private >/dev/null 2>&1 && echo "UP $r/$(basename $out)"; done
done
echo WAN_PIPE_DONE
