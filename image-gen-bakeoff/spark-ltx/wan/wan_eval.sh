#!/bin/bash
# Wan 2.2 A14B GGUF vs fp16 in sd.cpp on the Spark: same DGL, prompts, seed.
# /w = ~/comfy-ltx. Writes /w/wan-eval/<task>/<build>/clipN.{avi,npy,log}
SD=/w/sdcpp/build/bin/sd-cli; S=/w/wan/src; G=/w/gguf/wan; E=/w/wan-eval
q='"'
# Gemma (~33 GB) stays resident on the Spark; fp16 Wan needs ~75 GB. Wait for
# room before every clip instead of pushing the box into an OOM.
memwait() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt ${NEED_GB:-78} ]; do
  [ -z "$warned" ] && echo "waiting for ${NEED_GB:-78} GB available ($(date +%H:%M))" && warned=1; sleep 60; done; warned=; }
run() {  # task build clip prompt [first_frame]
  local task=$1 b=$2 i=$3 prompt=$4 first=$5
  local tq=${b%%-te_*} te=fp16; [[ $b == *-te_* ]] && te=${b##*-te_}
  local low high text
  if [ $tq = fp16 ]; then low=$S/wan2.2_${task}_low_noise_14B_fp16.safetensors; high=$S/wan2.2_${task}_high_noise_14B_fp16.safetensors
  else low=$G/wan2.2-$task-a14b-low-noise-$tq.gguf; high=$G/wan2.2-$task-a14b-high-noise-$tq.gguf; fi
  # quantized experts run with the Q8_0 encoder unless the build names one
  [ $tq != fp16 ] && [[ $b != *-te_* ]] && te=q8_0
  [ $te = fp16 ] && text=$S/umt5_xxl_fp16.safetensors || text=$G/umt5-xxl-encoder-$te.gguf
  local out=$E/$task/$b/clip$i; mkdir -p $E/$task/$b
  [ -s $out.npy ] && return
  memwait
  local t0=$(date +%s)
  sed -e "s|^    model_path = .*|    model_path = $q$low$q|" \
      -e "s|^    high_model_path = .*|    high_model_path = $q$high$q|" \
      -e "s|^    text_path = .*|    text_path = $q$text$q|" \
      -e "s|^    output_path = .*|    output_path = $q$out.avi$q|" \
      -e "s|^    first_frame_path = .*|    first_frame_path = $q$first$q|" \
      -e "s|^    prompt = .*|    prompt = $q$prompt$q|" \
      /w/wan/wan22-$task-a14b.dgl > $out.dgl
  $SD -M dgl --script $out.dgl --tensor frames $out.npy -v > $out.log 2>&1
  echo "$task $b clip$i rc=$? $(( $(date +%s) - t0 ))s"
}
P1="Archival 16mm film footage from 1961. Inside a concrete fallout shelter, a civil-defense officer in a helmet walks slowly past steel bunk beds and shelves of canned food, the bare bulb above him flickering. Black and white, film grain, scratches."
P2="Super 8 home movie from 1974. A family picnic by a lake: a father lights a charcoal grill, children run across the grass, a mother waves at the camera. Handheld, faded warm colors, heavy grain."
P3="VHS camcorder footage from 1994. A kid blows out candles on a birthday cake in a dim living room while relatives clap; the camera zooms in clumsily. Video noise, color bleeding, warm tungsten light."
I1="The bare bulb flickers and a man in a civil-defense helmet walks slowly past the bunks toward the camera. Documentary film, grain."
I2="Steam rises from a pot on the stove, a woman in an apron walks in and wipes the yellow table. Kodachrome home movie, grain."
for b in ${T2V_BUILDS:-fp16 q8_0 q6_K q5_K q4_K q3_K q4_K-te_q4_K fp16-te_q8_0}; do
  run t2v $b 1 "$P1"; run t2v $b 2 "$P2"; run t2v $b 3 "$P3"
done
for b in ${I2V_BUILDS:-fp16 q8_0 q4_K}; do
  run i2v $b 1 "$I1" /w/wan/first/1961-bunker.png; run i2v $b 2 "$I2" /w/wan/first/1954-kitchen.png
done
echo WAN_EVAL_DONE
