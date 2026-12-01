#!/bin/bash
# LTX-2.5 GGUF vs bf16 in sd.cpp on the Spark: same DGL pass, prompts, seed.
# Runs inside nvcr.io/nvidia/pytorch with /w = ~/comfy-ltx. Writes /w/ltx-eval/<build>/<prompt>.{avi,npy,log}
SD=/w/sdcpp/build/bin/sd-cli; M=/w/models; G=/w/gguf/ltx; E=/w/ltx-eval; mkdir -p $E
declare -A DIT TE
DIT[bf16]=$M/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors; TE[bf16]=$M/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
for t in q8_0 q6_K q5_K q4_K q3_K; do DIT[$t]=$G/ltx-2.5-22b-distilled-$t.gguf; TE[$t]=$G/gemma4-12b-with-proj-ltx-2.5-q8_0.gguf; done
DIT[q4_K-te_q4_K]=$G/ltx-2.5-22b-distilled-q4_K.gguf; TE[q4_K-te_q4_K]=$G/gemma4-12b-with-proj-ltx-2.5-q4_K.gguf
# controls: which half moves the picture
DIT[q8_0-te_bf16]=$G/ltx-2.5-22b-distilled-q8_0.gguf; TE[q8_0-te_bf16]=$M/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
DIT[bf16-te_q8_0]=$M/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors; TE[bf16-te_q8_0]=$G/gemma4-12b-with-proj-ltx-2.5-q8_0.gguf
# f32-norm builds (the published ones)
for t in q8_0 q6_K q5_K q4_K q3_K; do DIT[$t-nf]=$G/ltx-2.5-22b-distilled-$t-normf32.gguf; TE[$t-nf]=$G/gemma4-12b-with-proj-ltx-2.5-q8_0-normf32.gguf; done
DIT[q4_K-nf-te_q4_K-nf]=$G/ltx-2.5-22b-distilled-q4_K-normf32.gguf; TE[q4_K-nf-te_q4_K-nf]=$G/gemma4-12b-with-proj-ltx-2.5-q4_K-normf32.gguf
DIT[bf16-te_q8_0-nf]=$M/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors; TE[bf16-te_q8_0-nf]=$G/gemma4-12b-with-proj-ltx-2.5-q8_0-normf32.gguf
P1="Archival 16mm film footage from 1961. Inside a concrete fallout shelter, a civil-defense officer in a helmet walks slowly past steel bunk beds and shelves of canned food, the bare bulb above him flickering. Black and white, film grain, scratches."
P2="Super 8 home movie from 1974. A family picnic by a lake: a father lights a charcoal grill, children run across the grass, a mother waves at the camera. Handheld, faded warm colors, heavy grain."
P3="VHS camcorder footage from 1994. A kid blows out candles on a birthday cake in a dim living room while relatives clap; the camera zooms in clumsily. Video noise, color bleeding, warm tungsten light."
for b in ${BUILDS:-bf16 q8_0 q6_K q5_K q4_K q3_K q4_K-te_q4_K}; do
  mkdir -p $E/$b
  for i in 1 2 3; do
    p=P$i; out=$E/$b/clip$i
    [ -s $out.npy ] && continue
    t0=$(date +%s)
    q='"'
    sed -e "s|^    model_path = .*|    model_path = $q${DIT[$b]}$q|" \
        -e "s|^    text_path = .*|    text_path = $q${TE[$b]}$q|" \
        -e "s|^    output_path = .*|    output_path = $q$out.avi$q|" \
        -e "s|^    prompt = .*|    prompt = $q${!p}$q|" \
        /w/ltx25-distilled-t2v.dgl > $out.dgl
    $SD -M dgl --script $out.dgl --tensor frames $out.npy -v > $out.log 2>&1
    echo "$b clip$i rc=$? $(( $(date +%s) - t0 ))s"
  done
done
echo LTX_EVAL_DONE
