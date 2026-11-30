#!/bin/bash
# LTX-2.5 GGUF with sd.cpp's converter (runs in a container, writes /w/gguf/ltx)
SD=/w/sdcpp/build/bin/sd-cli; M=/w/models; O=/w/gguf/ltx; mkdir -p $O
conv() { [ -s "$2" ] && return; $SD -M convert -m "$1" -o "$2" --type "$3" > "$2.log" 2>&1 && echo "OK $(du -h "$2" | cut -f1) $(basename $2)" || echo "FAIL $2"; }
for t in q8_0 q6_K q5_K q4_K q3_K; do conv $M/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors $O/ltx-2.5-22b-distilled-$t.gguf $t; done
for t in q8_0 q4_K; do conv $M/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors $O/gemma4-12b-with-proj-ltx-2.5-$t.gguf $t; done
echo LTX_CONVERT_DONE
