# Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview): findings

Run 2026-12-20 on a RunPod A100 80 GB PCIe (117 GB RAM, 500 GB volume),
llama.cpp master 3b72f5d. `poc/nano_pipeline.sh` is the recipe of the
published files (the run itself was a few ad-hoc steps: conversion, mmproj,
imatrix, the IQ3_S / IQ2 tries, then Q3_K and Q2_K).

## The checkpoint

- `mistralai/NemoChonk-Nano-95B-A7B-Preview`, Mistral's native format
  (`consolidated-*.safetensors`, `params.json`, `tekken.json`), 63 GB: the
  512 routed experts per MoE layer in MXFP4 (trained with it:
  `experts_fake_quant: mxfp4`), attention / shared experts in FP8 (block 32,
  ue8m0 scales), the rest bf16. No bf16 release.
- Architecture: 72 blocks in `hybrid_layer_pattern` (gated DeltaProduct "M"
  layers with 3 Householder steps, DSA sparse attention "*" layers with a
  lightning indexer, latent MoE "E" with 768-wide expert latents, a few
  dense FFNs), a 3-stream wide residual, an MTP layer, a 1.6 B Pixtral-style
  vision encoder.
- License: Mistral 5 Ecosystem Open-Weight License (modified MIT;
  redistribution of derivatives with the notice; section 2 requires a
  commercial license for "Model as a Service" businesses and companies over
  USD 1 B yearly revenue).

## GGUF

- `convert_hf_to_gguf.py --mistral-format --outtype bf16` (needs
  `mistral-common`) writes the experts as native MXFP4 and the FP8 weights as
  bf16, with the MTP layer: 59.9 GB, 49.6 GB of it experts.
- **Torch threads:** on a 128-core pod the converter ran at 2 MB/s (7 h):
  torch on 252 threads for thousands of small per-expert tensors. With
  `OMP_NUM_THREADS=4` it repacks 64 experts in 2.4 s instead of 97 s; the
  whole conversion took ~8 min.
- `--mmproj --outtype q8_0` converts the vision encoder (1.83 GB); llama.cpp
  master runs it (`loaded multimodal model`).
- Reference for KL: that bf16 + MXFP4 GGUF (Mistral's weights without loss).
  llama-perplexity, 20 x 1024 tokens, wikitext-2 test / Python stdlib code.

| build | size | PPL ratio wiki / code | KL mean wiki / code | KL p99 wiki | same top-1 wiki / code |
|---|---|---|---|---|---|
| experts MXFP4, rest Q8_0 | 55.18 GB | 1.0001 / 1.0005 | 0.0017 / 0.0018 | 0.016 | 98.1 / 99.1 % |
| experts Q3_K | 45.70 GB | 1.051 / 1.055 | 0.051 / 0.080 | 0.54 | 90.8 / 93.6 % |
| experts IQ3_S | 45.70 GB | 1.133 / 1.108 | 0.129 / 0.150 | 1.09 | 84.9 / 90.0 % |
| experts Q2_K | 36.21 GB | 1.250 / 1.269 | 0.248 / 0.306 | 2.49 | 80.4 / 85.9 % |

- Q3_K beats IQ3_S by a wide margin at equal size on these MXFP4-trained
  experts (on Glimmer's bf16 MLP, IQ3_S was the good one).
- **The published imatrix is wikitext only.** The calibration file was all of
  wikitext-2 train (~2.5 M tokens) followed by code, and llama-imatrix reads
  the first 200 x 1024 tokens (codex review of PR #59). `nano_pipeline.sh` now
  interleaves the two; the published builds weren't redone.
- The imatrix has no entries for
  layer 40's `ffn_up_exps` / `ffn_down_exps`: some of the 512 experts got no
  calibration tokens, and llama.cpp drops a tensor with partial expert data.
  Q3_K / Q2_K quantize those two without it; IQ2_XXS refuses ("Missing
  importance matrix ... very low-bit"), so no IQ2 builds.
- `--tensor-type ffn_up_exps=iq2_m` is rejected: IQ2_M is an ftype preset,
  not a tensor type.
- Checked on llama-server with the MXFP4 build: photo described correctly,
  text image transcribed exactly (mmproj), a `get_weather` tool call parsed
  as `tool_calls`, MTP draft acceptance 0.61 (`--spec-type draft-mtp`).
- The chat template is llama.cpp's community template for the Tekken
  tokenizer.

## Not done

- MLX: the upstream mlx-lm PR (#2203, third party) is text only, the author
  already published lossless MXFP4 MLX builds, and 55 GB doesn't fit the
  24 GB Mac; skipped.

## Gotchas

- The pod's 500 GB volume quota ran out twice (base GGUF 60 GB, builds 30-55
  GB each, split copies, KL base files 5.4 GB each, a 56 GB BF16 snapshot for
  another job): `Disk quota exceeded` killed GPTQ, llama-quantize and an
  upload at once. Delete builds once uploaded.
- HF's 50 GB file limit: the 55 GB build is split with `llama-gguf-split
  --split-max-size 40G`.
