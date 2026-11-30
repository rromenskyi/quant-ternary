#!/bin/bash
# Wan 2.2 A14B fp16 sources (public repo, no token) into /w/wan/src.
export PATH=/tmp/.local/bin:$PATH HF_HOME=/tmp/hfhome
pip install -q --user huggingface_hub hf_xet 2>/dev/null
S=/w/wan/src; mkdir -p $S
R=Comfy-Org/Wan_2.2_ComfyUI_Repackaged
for p in vae/wan_2.1_vae.safetensors text_encoders/umt5_xxl_fp16.safetensors \
         diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors diffusion_models/wan2.2_t2v_low_noise_14B_fp16.safetensors \
         diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors; do
  dst=$S/$(basename $p); [ -s $dst ] && continue
  for i in 1 2 3; do
    hf download $R split_files/$p --local-dir /w/wan/.dl >/dev/null 2>/w/wan/dl.err && mv /w/wan/.dl/split_files/$p $dst && break; sleep 30
  done
  [ -s $dst ] && echo "OK $(du -h $dst | cut -f1) $(basename $p)" || { echo "FAIL $p"; tail -2 /w/wan/dl.err; }
done
rm -rf /w/wan/.dl; echo WAN_DL_DONE
