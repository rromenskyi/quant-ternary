#!/bin/bash
# DiT and text-encoder GGUFs with sd.cpp's converter (the B50's runtime reads them)
M=/workspace/runpod-slim/ComfyUI/models
SD=/workspace/sdcpp/build/bin/sd-cli
conv() { # src out type
  [ -s "$2" ] && return
  $SD -M convert -m "$1" -o "$2" --type "$3" > "$2.log" 2>&1 && echo "OK $(du -h "$2" | cut -f1) $2" || echo "FAIL $2"
}
mkdir -p /workspace/gguf/{flux3,flux3-base,zimage,te}
cd /workspace/gguf
for t in q8_0 q6_K q5_K q4_K; do
  conv $M/diffusion_models/flux3-image-klein-bf16.safetensors flux3/flux-3-image-klein-$t.gguf $t
  conv $M/diffusion_models/flux3-image-klein-base-bf16.safetensors flux3-base/flux-3-image-klein-base-$t.gguf $t
  conv $M/diffusion_models/z_image_turbo_bf16.safetensors zimage/z-image-turbo-$t.gguf $t
done
for t in q8_0 q6_K q4_K; do
  conv $M/text_encoders/qwen3vl_4b_bf16.safetensors te/qwen3-vl-4b-flux3-$t.gguf $t
  conv $M/text_encoders/qwen_3_4b.safetensors te/qwen3-4b-zimage-$t.gguf $t
done
echo CONVERT_DONE
