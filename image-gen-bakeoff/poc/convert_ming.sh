#!/bin/bash
M=/workspace/runpod-slim/ComfyUI/models
SD=/workspace/sdcpp/build/bin/sd-cli
conv() { [ -s "$2" ] && return; $SD -M convert -m "$1" -o "$2" --type "$3" > "$2.log" 2>&1 && echo "OK $(du -h "$2" | cut -f1) $2" || echo "FAIL $2"; }
mkdir -p /root/work/gguf/ming
cd /root/work/gguf
for t in q8_0 q4_K q6_K; do conv $M/text_encoders/ming_image_0.2_ling_mini_2.0_bf16.safetensors ming/ling-mini-2.0-ming-image-0.2-$t.gguf $t; done
for t in q8_0 q6_K q5_K q4_K; do conv $M/diffusion_models/ming_image_0.2_design_bf16.safetensors ming/ming-image-0.2-design-$t.gguf $t; done
echo MING_CONVERT_DONE
