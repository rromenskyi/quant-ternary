# Findings: open image and video models for period "found photos", and GGUF builds for a 16 GB card

Goal (2026-11-29): pick open models that generate believable 1950s–2000s
photographs and short clips for period-style video content, and
build quantized versions that run on an Intel Arc Pro B50 (16 GB) through
stable-diffusion.cpp. Quantized builds published.

Hardware: one RunPod A100-SXM4-80GB (ComfyUI 0.45 template, CUDA 13.2), plus
the DGX Spark (GB10, 121 GB unified) for the LTX-2.5 service.

## 1. Candidates

License filter for commercial use of the outputs (2026-11-29): Qwen-Image 2.1 and
Ideogram 4 are non-commercial; MiniMax H3 and everything built on it
(Hyperflow H3, Pika H3 Flex) exclude the US in their license. Left:

| Model | License | Size |
|---|---|---|
| FLUX.3 Image Klein (distilled, base) | FLUX Kommunity (outputs commercial under US$5M revenue) | 5.6B DiT + Qwen3-VL-4B |
| Ming-Image-0.2-Design | MIT | 6B DiT + Ling-mini-2.0 16B MoE |
| Z-Image-Turbo | Apache-2.0 | 6B DiT + Qwen3-4B |
| HiDream-O1-Image | MIT | 8.8B, one file + Gemma 4 E4B |
| LTX-2.5 (video, sound) | LTX-2.x Community (free under US$10M revenue) | 22B + Gemma 4 12B |
| Wan 2.2 A14B (video) | Apache-2.0 | 2 x 14B experts + umT5-XXL |

## 2. Blind test (images)

12 period scenes x 2 seeds, each model with its authors' settings at its
native 16:9 size, no prompt upsampler (`poc/prompts.json`, `poc/run_images.py`).
Shuffled, unlabeled, one pick per round (`page/`), then unblinded (`report/`).

| Model | Picks of 24 | s/frame (A100) | Steps |
|---|---|---|---|
| FLUX.3 Klein distilled | 9 | 10 | 16, CFG 1, 1920x1088 |
| Ming-Image 0.2 | 6 | 20 | 12, CFG 1, 2560x1440 |
| Z-Image Turbo | 5 | 7 | 8, CFG 1, 1920x1088 |
| HiDream-O1 | 3 | 37 | 40, CFG 5, 2560x1440 |
| none | 1 | | |

FLUX.3 Klein base (50 steps) finished after the vote and is only in the
report. All models make object-coherence errors (hands, nails, rings,
handles, text, a soldier fused with his duffel bag, a 1990s dishwasher in
1954): the user's reading was that atmosphere decides and local defects are
for edit passes, not for a model choice. Ming ran with ComfyUI's int8 text
encoder here.

## 3. Video

Four 5-second period clips (16 mm, Super 8, VHS, newsreel) at 1280x720:
LTX-2.5 (bf16, two-stage with the x2 latent upscaler, sound) took about 100 s
a clip on the A100 (294 s for the first, with loading); Wan 2.2 A14B (fp8
experts, 20 steps, CFG 3.5) 24-25 minutes. The user picked LTX after two Wan
clips; Wan was stopped. Both get GGUF builds.

On the DGX Spark (Docker, ComfyUI 0.46, bf16 weights) LTX-2.5 runs at about
A100 speed: 94-122 s per 5 s clip at 1280x704 (116 s for the first, loading
68 GB of weights). Free memory never went under 64 GB. Service: `spark-ltx/`.

## 4. GGUF builds in stable-diffusion.cpp

Converter: `sd-cli -M convert --type ...` (stable-diffusion.cpp `b3319c0`),
from ComfyUI's bf16 files. Measured with `poc/eval_sdcpp.py`: every build
renders the same prompts and seed as the bf16 build through `sd-cli`
(`--offload-to-cpu --vae-tiling`), LPIPS (AlexNet) / SSIM / PSNR against the
bf16 image, peak GPU memory of the process from `nvidia-smi` (MiB).
stable-diffusion.cpp is deterministic: a bf16 rerun gave byte-identical
images (LPIPS 0, PSNR inf), so every difference below is quantization.

FLUX.3 Klein distilled (12 prompts, 1920x1088, text encoder Q8_0 unless noted):

| build | peak MiB | LPIPS | SSIM | PSNR |
|---|---|---|---|---|
| bf16 | 18264 | — | — | — |
| Q8_0 | 10672 | 0.054 | 0.934 | 26.7 |
| Q6_K | 9572 | 0.072 | 0.912 | 24.6 |
| Q5_K | 8966 | 0.123 | 0.852 | 21.3 |
| Q4_K | 8396 | 0.194 | 0.771 | 19.6 |
| Q4_K + TE Q4_K | 6668 | 0.235 | 0.725 | 17.9 |

Z-Image Turbo (6 prompts, 1920x1088):

| build | peak MiB | LPIPS | SSIM | PSNR |
|---|---|---|---|---|
| bf16 | 21102 | — | — | — |
| Q8_0 (TE Q8_0) | 12108 | 0.156 | 0.836 | 20.9 |
| Q6_K | 10684 | 0.388 | 0.662 | 15.1 |
| Q4_K | 9172 | 0.485 | 0.595 | 13.3 |
| TE Q8_0 only | 17594 | 0.080 | 0.906 | 25.8 |
| DiT Q8_0 only | 15616 | 0.123 | 0.866 | 23.0 |

Ming-Image 0.2 (6 prompts, 2560x1440):

| build | peak MiB | LPIPS | SSIM | PSNR |
|---|---|---|---|---|
| bf16 | 47518 | — | — | — |
| Q8_0 (TE Q8_0) | 27242 | 0.235 | 0.808 | 19.6 |
| Q6_K | 25820 | 0.435 | 0.658 | 15.0 |
| Q4_K | 24306 | 0.566 | 0.555 | 12.4 |
| Q4_K + TE Q4_K | 16056 | 0.574 | 0.549 | 12.2 |

FLUX.3 Klein base (3 prompts, 50 steps, CFG 3.5): bf16 18244 MiB; Q8_0
10654 MiB, LPIPS 0.117 / SSIM 0.890; Q4_K 8376 MiB, LPIPS 0.349 / SSIM 0.670.
The guided 50-step base drifts more than the 16-step distilled model.

16 GB card simulation (`--max-vram 15`, 2 prompts each, `results/gguf-eval-cap15.json`):
every build tried ran — FLUX.3 Q8_0 10672 MiB, Z-Image Q8_0 12108 MiB, Ming Q8_0
with the Q8_0 encoder 15858 MiB at 2560x1440 and at 1920x1088 (sd.cpp streams
the weights within the budget), Ming Q4_K + Q4_K encoder 15130 MiB. CUDA
only: Vulkan on an Arc card was not available to test.

Reading: FLUX.3 Klein barely moves even at Q4_K (same composition, figure
for figure). Z-Image Turbo (8 steps) and Ming move more: at Q8_0 the
layout holds with changed details; from Q6_K down the same seed gives a
different, still plausible picture (Ming Q4_K added a third man to the
bunker). Q8_0 is the recommendation for all three. Ming's memory peak is
its text encoder stage (Ling Q8_0 is 17.2 GiB on the GPU).

Pictures: `img/quant-ladder-1961-bunker.jpg` (bf16 / Q8_0 / Q6_K / Q4_K per
model, sd.cpp) and `img/grid_1961-bunker.jpg`, `img/grid_1972-gas-station.jpg`
(ComfyUI frame the vote saw / sd.cpp bf16 / sd.cpp Q8_0). The two runtimes
draw different compositions at the same seed (other RNG and sampler code),
with the same period look per model; Ming in sd.cpp, with the rebuilt 0.2
encoder, looks like Ming in ComfyUI with the official int8 encoder.

## 5. Things found on the way

- **Ming 0.2's text encoder.** stable-diffusion.cpp loads the Ming encoder
  only in bf16 or GGUF ("INT8/W4A8 text encoder experts are not supported");
  ComfyUI ships 0.2's only in int8/w4a8. inclusionAI's 0.1 and 0.2 repos have
  identical `mllm/` (Ling) LFS hashes; only `connector/` and `mlp/` changed.
  `poc/ming_te_02.py` takes ComfyUI's bf16 0.1 encoder, checks its 345
  connector/projection tensors equal inclusionAI's 0.1 files (fp32 there,
  bf16 in ComfyUI's file: equal after the cast), swaps in 0.2's.
- **LTX-2.5 in stable-diffusion.cpp** needs the conv video VAE
  (`ltx-2.5-video-vae-conv-bf16.safetensors`): the default one is a diffusion
  decoder it does not implement.
- **Disk.** The 350 GB volume filled at 329 GB mid-conversion (`Disk quota
  exceeded`); GGUF work moved to the container disk.
- **HF private storage is limited**: staging multi-GB GGUFs in private HF
  repos failed with "Private storage limit reached". Stage on disk instead.
- **Pipeline bug (fixed):** the first Wan script deleted each GGUF after the
  upload whether or not the upload succeeded; two T2V experts were lost and
  are converted again.
- `pgrep -f`/`pkill -f` patterns match the ssh command that runs them: use
  scripts on the remote side or skip own PIDs.
- The ComfyUI templates' saved `extra.prompt` metadata references files
  (an LTX vocoder) the graph does not use: ignore it when checking downloads.

## 6. stable-diffusion.cpp quantizes norm weights (2026-11-30)

`sd-cli -M convert --type q8_0|qN_K` quantizes 1-D tensors along with the
matrices: RMSNorm/LayerNorm weights (`input_layernorm`, `q_norm`, `k_norm`,
`norm1`, `cap_embedder.0` — an RMSNorm in Z-Image/Ming — `ln_q`), and in Ling's
MoE the router `expert_bias`. llama.cpp never quantizes these. In the builds
of section 4 (header read of the published files): FLUX.3's DiT kept its
norms in BF16 (so it barely moved even at Q4_K), but its Qwen3-VL encoder had
197 Q8_0 norms, Z-Image's DiT 204 and encoder 145, Ming's DiT 204 and encoder
202. The "Z-Image and Ming are sensitive to quantization" reading of section 4
was largely this.

Found on LTX-2.5 (on the Spark, `spark-ltx/ltx_eval.sh` + `ltx_metrics.py`:
3 period prompts, seed 1, 97 frames 960x544, one distilled pass through
`ltx25-distilled-t2v.dgl`, every 8th frame vs bf16). With the default
converter every quant was equally far from bf16 (LPIPS 0.67-0.68 from Q8_0 to
Q3_K, Q3_K "better" than Q8_0) and the clips had lost the prompt's period look
(16 mm / Super 8 / VHS came out as modern cinema). Controls: Q8_0 DiT + bf16
encoder 0.146; bf16 DiT + Q8_0 encoder 0.680: the Gemma encoder's quantized
norms. Converted again with
`--tensor-type-rules 'norm\.weight$=f32,layer_scalar=f32'`:

| LTX-2.5 build (norms f32) | LPIPS | SSIM | PSNR |
|---|---|---|---|
| encoder Q8_0 only | 0.099 | 0.879 | 26.3 |
| Q8_0 (+ encoder Q8_0) | 0.142 | 0.842 | 24.2 |
| Q6_K | 0.168 | 0.806 | 23.4 |
| Q5_K | 0.207 | 0.773 | 21.9 |
| Q4_K | 0.251 | 0.746 | 21.2 |
| Q3_K | 0.344 | 0.672 | 19.1 |
| Q4_K + encoder Q4_K | 0.385 | 0.609 | 17.8 |

Pictures: `img/ltx-quant-sheet-norms-quantized.jpg`, `img/ltx-quant-sheet-norms-f32.jpg`
(middle frames). Published as roman220220/LTX-2.5-GGUF (gated: Lightricks'
LTX-2.x Community License). The image models are converted again with the
wider rule set in `spark-ltx/img_convert.sh`, a check that no 1-D tensor is
left quantized, and measured again on the Spark (`results/gguf-eval-spark-normf32.json`: 6
prompts, seed 1, GB10; bf16 references rendered there too):

| build (all 1-D tensors f32) | before (section 4) | after: LPIPS | SSIM | PSNR |
|---|---|---|---|---|
| FLUX.3 Klein Q8_0 | 0.054 | 0.046 | 0.945 | 28.3 |
| FLUX.3 Klein Q4_K | 0.194 | 0.219 | 0.750 | 19.6 |
| FLUX.3 Klein Q4_K + encoder Q4_K | 0.235 | 0.215 | 0.744 | 18.8 |
| Z-Image Turbo Q8_0 | 0.156 | 0.109 | 0.880 | 23.2 |
| Z-Image Turbo Q6_K | 0.388 | 0.164 | 0.830 | 21.2 |
| Z-Image Turbo Q4_K | 0.485 | 0.336 | 0.701 | 16.7 |
| Ming 0.2 Q8_0 | 0.235 | 0.184 | 0.850 | 21.3 |
| Ming 0.2 Q6_K | 0.435 | 0.205 | 0.831 | 20.3 |
| Ming 0.2 Q4_K | 0.566 | 0.336 | 0.731 | 17.1 |
| Ming 0.2 Q4_K + encoder Q4_K | 0.574 | 0.382 | 0.696 | 16.2 |

(FLUX Q4_K's 0.194 → 0.219 is the prompt set: 12 prompts then, 6 now.) The
wider rule set also had to keep `cap_embedder.0.weight` (an RMSNorm),
`expert_bias` (Ling's MoE router) and `ln_*` (Ling's vision merger) in f32;
`img_queue2.sh` refuses to measure while any 1-D tensor is quantized. All
image GGUFs on HF were replaced with these builds (FLUX.3's Q8_0 transformers
came out byte-identical and stayed), cards updated, Kaggle re-mirrored.

## 7. Published (2026-11-29)

- [roman220220/FLUX.3-Image-Klein-GGUF](https://huggingface.co/roman220220/FLUX.3-Image-Klein-GGUF):
  distilled Q8_0/Q6_K/Q5_K/Q4_K, base Q8_0/Q4_K, Qwen3-VL-4B encoder Q8_0/Q4_K;
  FLUX Kommunity license + NOTICE (modified), no LLMTray promotion (the license
  allows non-commercial distribution only).
- [roman220220/Z-Image-Turbo-GGUF](https://huggingface.co/roman220220/Z-Image-Turbo-GGUF):
  Q8_0/Q6_K/Q4_K + Qwen3-4B encoder Q8_0.
- [roman220220/Ming-Image-0.2-Design-GGUF](https://huggingface.co/roman220220/Ming-Image-0.2-Design-GGUF):
  Q8_0/Q6_K/Q4_K + the 0.2 Ling encoder Q8_0/Q4_K + tokenizer.json.

Only measured builds were uploaded (Z-Image/Ming Q5_K and the base model's
Q6_K/Q5_K were converted but not measured, so not published). The RunPod pod
was terminated after copying every result (`data/`, git-ignored).

## 8. Pending

- LTX-2.5 and Wan 2.2 A14B GGUF builds and checks (the first attempt on the
  pod ran out of staging space).
