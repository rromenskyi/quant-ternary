# Findings: NVIDIA Dory 2.0 4B -> MLX (GPTQ) and GGUF (imatrix)

2026-12-22. Published: `roman220220/Dory2.0-4B-gptq-mlx-jang` (4.14 GB), `-small` (3.40 GB),
`roman220220/Dory2.0-4B-GGUF-jang-imatrix`. MLX model code: ipsupport-llc/mlx-lm#79.

## 1. Architecture

774 tensors, text only (no vision or audio tower). 52 sublayers = 14 input + 24 recurrent + 14
output; each is a gated delta product (23), full attention without positions (6) or a squared-ReLU
MLP (23). The recurrent block runs 1-4 times. Every recurrent and output sublayer has loop
conditioning (scale, shift, gate and a rank-256 adapter driven by loop progress and budget).

The delta product runs 3 delta-rule steps per token (one per Householder key/value pair): decay on
the first step, output read after the last. That maps onto the existing gated delta kernel by
making the sequence 3 times longer.

| part | parameters |
|---|---|
| MLP | 1736 M |
| delta layers | about 1.2 B |
| embeddings + output | 805 M |
| attention (6 layers) | about 0.15 B |
| loop conditioning, state update, a/b gates | about 190 M, kept BF16 |

## 2. Checking the port

- Same tokens, BF16 weights, MLX against NVIDIA's llama.cpp branch: KL 3e-5 (wikitext) and 5e-5
  (code) in fp32, 6e-4 in bf16.
- The first numbers were KL 0.045 / 0.073 with 99.7-99.9 % top-1 agreement. The cause was the file
  format, not the port: `llama-perplexity --kl-divergence-base` clips log-probs at max - 16, and over
  131k tokens the clipped tail adds about 1 % of fake probability mass. Compare only unclipped
  entries.
- A tiny random model passed every test while a parameter had the wrong name (`mixer.norm` for
  `mixer.norm.weight`). Only the real checkpoint showed it; there is a test on tensor names now.
- On an M5, MLX's TF32 matmuls move a tiny random model's logits by up to 1e-2 and more. Exact
  checks need the CPU or `MLX_ENABLE_TF32=0`. MLX's `BatchGenerator` uses its own GPU stream even
  when the default device is the CPU.

## 3. GPTQ on a looped block

Dory 1 was calibrated on the first loop only. Here the Hessian of a recurrent layer sums the inputs
of all its loops, collected in one pass of the BF16 model; batches take turns between 4 and 2 loops.
Scales and biases are rounded to BF16 before codes are chosen, since MLX stores them so.

20 x 512 tokens each, against BF16 in MLX:

| build | GB | loops | PPL text / code | KL text / code |
|---|---|---|---|---|
| GPTQ attn 8, delta 8, MLP 6 | 4.14 | 4 | 0.0 % / -0.1 % | 0.0027 / 0.0028 |
| | | 2 | 0.0 % / -0.2 % | 0.0028 / 0.0028 |
| GPTQ attn 8, delta 6, MLP 4 | 3.40 | 4 | +1.1 % / +0.7 % | 0.0232 / 0.0253 |
| | | 2 | +1.0 % / +0.6 % | 0.0245 / 0.0265 |
| plain rounding, same bits as the 3.40 GB build | 3.40 | 4 | +1.3 % / +1.3 % | 0.0336 / 0.0298 |
| | | 2 | +1.4 % / +1.1 % | 0.0362 / 0.0310 |

GPTQ lowers KL by about 30 % on text and 15 % on code against plain rounding at the same size.

## 4. GGUF

20 x 1024 tokens each, against NVIDIA's BF16 GGUF:

| file | GB | loops | PPL text / code | KL text / code |
|---|---|---|---|---|
| Q8_0 | 4.57 | 4 | +0.4 % / +0.1 % | 0.0012 / 0.0007 |
| | | 2 | +0.3 % / +0.1 % | 0.0011 / 0.0007 |
| Q6_K-jang | 4.15 | 4 | +0.3 % / 0.0 % | 0.0020 / 0.0013 |
| | | 2 | +0.3 % / 0.0 % | 0.0021 / 0.0012 |
| Q4_K-jang | 3.81 | 4 | +0.6 % / +0.3 % | 0.0118 / 0.0061 |
| | | 2 | +0.4 % / +0.2 % | 0.0111 / 0.0060 |
| Q4_K-small | 3.18 | 4 | +0.9 % / +0.6 % | 0.0207 / 0.0106 |
| | | 2 | +0.8 % / +0.6 % | 0.0209 / 0.0107 |

- `llama-imatrix` segfaults on Dory 2.0: `collect_imatrix` reads `src[0]->name`, and `ggml_arange`
  (the loop embedding) has no sources. `poc/imatrix-null-src.patch`; not reported upstream yet.
- Generation, 4 prompts at 2 loops: temperature 1.0 gave 4/4 for BF16, Q6_K-jang, Q4_K-jang and
  Q4_K-small. Greedy failed once for BF16 and once for Q4_K-jang (repeated its final answer to the
  7000-token limit). Answers take 500-3000 tokens, so short limits look like a broken model.

## 5. Practical

- Build of NVIDIA's branch: shan18/llama.cpp@c7a2009, CUDA 12.9, sm_121, on the Spark.
- MLX CUDA in a slim container needs `nvidia-cuda-runtime-cu12` and `CUDA_HOME` pointing at it, for
  the headers its JIT includes.
- MLX has no CUDA kernel for the delta rule, so it steps through the sequence in Python: about 14
  minutes per model for 80 x 512 tokens on an A100. Do such checks where time is free.

Not done: benchmarks, speed on a Mac, self-speculative decoding (draft at 1 loop) in MLX.
