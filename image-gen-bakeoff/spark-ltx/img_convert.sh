#!/bin/bash
# Image-model GGUF with f32 norm weights (sd.cpp's converter quantizes 1-D
# norm weights otherwise). Runs in a container on the Spark, writes /w/gguf/img.
SD=/w/sdcpp/build/bin/sd-cli; M=/w/models; O=/w/gguf/img; mkdir -p $O
RULES='norm[^.]*\.weight$=f32,norm[^.]*\.scale$=f32,layer_scalar=f32,cap_embedder\.0\.weight$=f32,expert_bias$=f32,proj_directvlm\.0\.weight$=f32,(^|\.)ln_[^.]*\.weight$=f32'
conv() { [ -s "$2" ] && return; $SD -M convert -m "$1" -o "$2" --type "$3" --tensor-type-rules "$RULES" > "$2.log" 2>&1 && echo "OK $(du -h "$2" | cut -f1) $(basename $2)" || echo "FAIL $2"; }
for t in q8_0 q4_K; do conv $M/text_encoders/qwen3vl_4b_bf16.safetensors $O/text-encoder-qwen3-vl-4b-$t.gguf $t; done
for t in q8_0 q6_K q5_K q4_K; do conv $M/diffusion_models/flux3-image-klein-bf16.safetensors $O/flux-3-image-klein-$t.gguf $t; done
for t in q8_0 q4_K; do conv $M/diffusion_models/flux3-image-klein-base-bf16.safetensors $O/flux-3-image-klein-base-$t.gguf $t; done
conv $M/text_encoders/qwen_3_4b.safetensors $O/text-encoder-qwen3-4b-q8_0.gguf q8_0
for t in q8_0 q6_K q4_K; do conv $M/diffusion_models/z_image_turbo_bf16.safetensors $O/z-image-turbo-$t.gguf $t; done
for t in q8_0 q6_K q4_K; do conv $M/diffusion_models/ming_image_0.2_design_bf16.safetensors $O/ming-image-0.2-design-$t.gguf $t; done
TE=$M/text_encoders/ming_image_0.2_ling_mini_2.0_bf16.safetensors
if [ -s $TE ]; then for t in q8_0 q4_K; do conv $TE $O/text-encoder-ling-mini-2.0-ming-image-0.2-$t.gguf $t; done; fi
echo IMG_CONVERT_DONE
