#!/bin/bash
# Wan 2.2 A14B experts + UMT5-XXL to GGUF with sd.cpp's converter. 1-D tensors
# (norms) and the per-block modulation vectors stay f32: the converter would
# quantize them otherwise (see FINDINGS section 6). Writes /w/gguf/wan.
# ONLY="list of output names" limits the run (used for the first check).
SD=/w/sdcpp/build/bin/sd-cli; S=/w/wan/src; O=/w/gguf/wan; mkdir -p $O
RULES='norm[^.]*\.weight$=f32,norm[^.]*\.scale$=f32,(^|\.)ln_[^.]*\.weight$=f32,modulation$=f32,layer_norm\.weight$=f32'
conv() {
  [ -n "$ONLY" ] && [[ " $ONLY " != *" $(basename $2) "* ]] && return
  [ -s "$2" ] && return
  $SD -M convert -m "$1" -o "$2" --type "$3" --tensor-type-rules "$RULES" > "$2.log" 2>&1 && echo "OK $(du -h "$2" | cut -f1) $(basename $2)" || echo "FAIL $2"
}
for t in q8_0 q4_K; do conv $S/umt5_xxl_fp16.safetensors $O/umt5-xxl-encoder-$t.gguf $t; done
for task in t2v i2v; do for noise in high low; do for t in q8_0 q6_K q5_K q4_K q3_K; do
  conv $S/wan2.2_${task}_${noise}_noise_14B_fp16.safetensors $O/wan2.2-$task-a14b-$noise-noise-$t.gguf $t
done; done; done
echo WAN_CONVERT_DONE
