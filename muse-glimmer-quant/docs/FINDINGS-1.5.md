# Muse Glimmer 1.5 30B: findings

Pipeline: `poc/muse15_pipeline.sh` (CUDA pod, A100 80 GB PCIe, 188 GB RAM).
Run 2026-12-20, llama.cpp master 18e1bd7, MLX 0.33.0 (cuda), mlx-lm fork
branch `glimmer-15`.

## What Meta ships, and what that changes

- `meta-models/Muse-Glimmer-1.5-30B-INT4` holds the **quantization-aware-trained**
  (QAD) language model: `fractional_q4`, group size 256, fp16 scale and fp16
  fractional zero point per group, packed codes. Per Meta's spec the
  dequantized weights are bit-exact trained values.
- The BF16 repo is **not** the dequantized INT4 model: on a probed layer
  (layer 3 `k_proj`) the BF16 weights differ from the INT4 dequant by 11.8 %
  relative norm. The INT4 checkpoint is the model; the BF16 one is a
  different (pre-QAD) set of weights.
- Meta's own GGUF (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) stores the QAD
  weights losslessly as Q4_K (all text tensors Q4_K, per its own
  description). Re-uploading a text Q4_K adds nothing.
- Meta's guidance: re-quantizing at a smaller group from the dequantized
  weights costs +3.1 to +3.7 % perplexity; reuse the codes instead.
- The INT4 repo's vision tower is post-training quantized (INT4 affine gs 32
  for q/k/proj/fc1, INT8 symmetric gs 32 for v_proj/fc2), calibrated with the
  INT4 LM. `vision_projection` and the adapter are bf16 and were trained with
  the INT4 language model, so they must come from the INT4 repo.
- No audio head. Inputs: text, image, video.

## MLX: lossless-code repack (`int4_to_mlx.py`)

- Meta's packing (two codes per byte, low nibble = even column) read as
  little-endian uint32 is exactly MLX's 4-bit packing: the codes are copied,
  not recomputed. Each gs 256 scale/offset is replicated to two gs 128 MLX
  groups (MLX supports 32/64/128 only); MLX bias = offset * scale.
- The only loss is the dtype of scales/biases. Probe on real layers:
  float32 exact (0 error), float16 0.066 % relative, bfloat16 0.79 %.
  float32/float16 scales with bf16 activations promote the matmul output to
  float32, and on MLX CUDA a float32-scale model failed outright
  (`cuGraphAddKernelNode ... invalid argument`). bfloat16 scales are what
  every stock mlx-lm / LLMTray runs, so that is the release.
- Reference for KL: the dense model from Meta's dequant formula (bf16),
  55.7 GB, `--dense`. 16 windows x 1024 tokens each:

| | ref PPL | repack PPL | KL mean | KL p99 | top-1 agree |
|---|---|---|---|---|---|
| wikitext-2 | 6.930 | 6.924 | 0.0013 | 0.0095 | 98.7 % |
| Python code | 1.944 | 1.947 | 0.0012 | 0.016 | 99.3 % |

  (8-bit-RTN noise level; the size is 15 GB for the text.)

## Vision (Glimmer 1.5 changes)

- 1.5 samples the learned position table with `meshgrid(indexing="ij")`;
  1.0 used `"xy"`, which swaps height and width (`use_ij_pos_encoding` in
  the vision config). Fork commit 8e97903 adds the flag (vLLM #75696 and
  llama.cpp #35153 do the same). transformers 5.27 has no 1.5 vision code,
  so it can't be the reference.
- Video (fork commit 45f7ce6, PR #78): frames sampled at 2 fps (at most 600,
  float64 linspace truncated), paired, each pair encoded on its own, features
  averaged over 2x2 patch blocks before the pixel shuffle (1.5's
  video_compression_ratio 4), frames resized so a pair gives at most 256
  tokens; prompt `<|vid_start|>`, per pair `Time: X.Xs` + its `<|video|>`
  tokens, `<|vid_frame_separator|>` / `<|vid_end|>` (vLLM #75696). The
  server takes base64 `video_url` parts (PyAV, else ffmpeg) and caps a
  request at 16,384 video tokens. On two synthetic videos (12 s of three
  coloured scenes with a word each; a 6 s frame counter) MLX and llama.cpp
  with Meta's GGUF + mmproj (and with ours) built prompts of the same length
  (1064 / 493 tokens) and answered the same (scenes in order with colours,
  words, starts 0.0 / 4.2 / 8.3 s). A frame pair is encoded together, so a
  fast counter reads as a blend of two frames in both runtimes.
- Feature cosine against the BF16 tower in float32 (with the INT4 repo's
  adapter/projection), mean / min over image tokens:

| tower | cats 640x480 | wide text 1400x300 | tall list 360x1100 |
|---|---|---|---|
| Meta PTQ (INT4/INT8 gs 32) | 0.953 / 0.24 | 0.992 / 0.68 | 0.975 / 0.36 |
| BF16 tower, RTN 8-bit gs 32 | 0.998 / 0.85 | 0.9997 / 0.99 | 0.9986 / 0.73 |
| BF16 tower, RTN 8-bit gs 64 | 0.998 / 0.89 | 0.9995 / 0.98 | 0.9990 / 0.95 |
| shipped tower, 1.0 position layout | 0.904 | 0.914 | 0.877 |

  Release: BF16 tower RTN 8-bit gs 64, adapter/projection bf16 from INT4.
- End to end through `mlx_lm.server` (image_url requests): both synthetic
  text images transcribed exactly, the COCO cats photo described correctly;
  prompt token counts equal llama.cpp's with Meta's GGUF + mmproj (561 /
  720 / 690), which answers the same.

## DFlash-2 drafter (`-INT4-assistant`)

- Same packing; repacked the same way (1.79 GB). Weight names match the
  fork's `mlx_lm.models.dflash`.
- The fork refused DFlash on Glimmer: 39 of 52 layers use a 2048-token
  sliding window, and `RotatingKVCache` stops being trimmable once it wraps.
  Fork commit 100dd45: `RotatingKVCache(slack=...)` keeps slots beyond the
  window the model masks to, and `rollback(n <= slack)` drops a rejected
  tail in both the linear (after a block) and ring layouts; Glimmer keeps
  16. Unit test: speculative blocks with rejected tails, far past an 8-token
  window, match a fresh run to ~7e-4 (plain incremental decoding is off by
  ~1e-3 the same way; a window that keeps the rejected tokens is off by 0.5).
- Tap convention: the config's `target_layer_ids` [1, 13, 25, 37, 49]
  (outputs of those layers, the fork's convention) is right; Meta's GGUF
  writes [2, 14, 26, 38, 50] (hidden-state index). With +1 the long-prompt
  acceptance falls from 0.60 to 0.45.
- Acceptance (share of tokens from the drafter, greedy, 400 tokens):
  code 0.66, prose 0.59, a 3224-token prompt (past the window) 0.60.
- Greedy DFlash text diverges from greedy plain text at token 61-142. At
  each divergence the two candidates are the target's own top-2 with a
  0.25-0.375 logit margin (bf16 near-tie), and a fresh full prefill picks
  the DFlash token: batched-vs-incremental bf16 rounding, not the rollback
  (it also happens on short prompts that never fill the window).
- tok/s on MLX CUDA here are not meaningful (JIT, CPU shared with
  llama-quantize); speed needs a Mac.

## GGUF

- `mmproj` Q8_0 from the BF16 tower + INT4 adapter/projection (2.06 GB),
  via `int4_to_hf_dense.py` (dense HF checkpoint) and
  `convert_hf_to_gguf.py --mmproj`. Meta's mmproj is the PTQ tower (Q4_1 /
  Q8_0, 1.66 GB).
- Smaller text builds: `llama-quantize --allow-requantize --pure Q4_K` on
  Meta's Q4_K with `--tensor-type` overrides keeps every other tensor byte
  for byte (exact QAD weights); only the overridden MLP tensors are
  requantized, with an imatrix from Meta's Q4_K (meant as wikitext train + 4 MB code,
  200 x 1024).
- KL vs Meta's Q4_K (llama-perplexity, 40 x 1024 tokens; base PPL wikitext
  6.327, code 2.094):

| build | size | PPL ratio wiki / code | KL mean wiki / code | KL p99 wiki | same top-1 wiki / code |
|---|---|---|---|---|---|
| Meta Q4_K (QAD, lossless) | 15.69 GB | 1 / 1 | 0 / 0 | 0 | 100 / 100 % |
| up+gate IQ3_S | 13.85 GB | 1.022 / 1.022 | 0.028 / 0.029 | 0.28 | 93.4 / 95.8 % |
| all MLP IQ3_S | 12.93 GB | 1.033 / 1.037 | 0.043 / 0.046 | 0.45 | 91.6 / 94.5 % |
| up+gate IQ3_XXS, down IQ3_S | 12.28 GB | 1.043 / 1.058 | 0.061 / 0.067 | 0.61 | 90.0 / 93.4 % |

  Going below Meta's QAD 4-bit costs far more per GB than the MLX repack's
  rounding (KL 0.0013): 1.8 GB saved = KL 0.028.
- Our mmproj Q8_0 with Meta's Q4_K and with the 12.93 GB build: both text
  images transcribed exactly, cats described correctly (same prompt token
  counts as Meta's mmproj).

## Review (codex, PR #58)

- The published GGUF imatrix is **wikitext only**: the calibration file was
  all of wikitext-2 train (~2.5 M tokens) followed by code, and llama-imatrix
  reads the first 200 x 1024 tokens. `muse15_pipeline.sh` now interleaves the
  two; the published files weren't redone. Cards say so.
- `kl_mlx.py` kept the reference log-probs in fp16 without renormalizing.
  Checked: a model against itself gives KL 1.7e-6 / -4e-7 (wikitext / code),
  1000x below the 0.0013 reported for the repack, so the numbers stand; the
  script renormalizes now.
- `int4_to_mlx.py --dense` with the default `--vision meta` would mix packed
  vision into a dense model: refused now.
- GGUF build / KL steps write to a temporary name and rename on success, so
  a step killed by the disk quota is redone.

## Gotchas

- `/workspace` on RunPod is a 300 GB quota: two dense references (56 GB
  each) plus llama-perplexity KL base files (~16 GB each at 40 x 1024 with a
  202k vocab) overflowed it mid-quantize; a truncated GGUF is left behind.
- `pkill -f <script name>` from an ssh command kills the ssh shell itself
  (its command line matches); kill by PID or port.
- `llama-quantize ... Q4_K 32` uses 32 threads; IQ3 requant of 52 layers
  took ~1 h, 120 threads ~15 min.
- The pod image has no `fuser`: `fuser -k PORT` silently did nothing and the
  next llama-server failed to bind, so requests went to the old one. Kill
  servers by PID.
- The GGUF converter for Mistral 5 Nano took 97 s per 64 experts with torch
  on 252 threads (a 128-core pod): thousands of small tensors. With
  `OMP_NUM_THREADS=4` it took 2.4 s; the 60 GB conversion ~8 min.
- `mlx_lm.server` treats the request's `model` field as a path to load; a
  dummy name returns 404.
- llama-mtmd-cli needs `--jinja` for this chat template.
