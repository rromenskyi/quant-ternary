---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM3-VL-2B
pipeline_tag: image-text-to-text
tags:
  - gguf
  - llama.cpp
  - lfm3
  - vision
  - mmproj
  - liquid
  - imatrix
  - jang
  - quantized
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# LFM3-VL-2B — GGUF + mmproj, imatrix + JANG-mixed

> ### ▶ GGUF build for ollama / llama.cpp
> This is the **GGUF** build (ollama / llama.cpp, CPU, CUDA, Vulkan). If you use
> [LLMTray](https://www.ipsupport.us/llmtray/) — IPSupport's local AI app for
> Apple Silicon, which runs MLX — use the MLX sibling
> [roman220220/LFM3-VL-2B-gptq-mlx-jang](https://huggingface.co/roman220220/LFM3-VL-2B-gptq-mlx-jang) instead.
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

A GGUF quantization of
[LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) — Liquid AI's
2B vision-language model: an LFM3-1.7B-class decoder and a 14-layer vision
encoder (gated 3x3 convolutions and attention over 16 px patches, 2 x 2
patches merged into one token). The decoder is a "tri-hybrid": gated short convolutions in 13 of 24 layers, full GQA attention
in 6 and sliding-window attention (256 tokens) in 5, each attention layer with
a per-head output gate. Two changes from a stock `Q4_K_M`:

1. **imatrix computed on a broad real corpus** (bartowski's
   `calibration_datav3` — code, prose, facts, multilingual).
2. **JANG-mixed precision**: the 11 attention layers (q, k, v, output and the
   output gate) and the tied embeddings at `Q8_0`, the 13 short-convolution
   layers' in/out projections at `Q6_K`, the feed-forward at the `Q4_K_M` base
   preset.

The vision encoder and projector are in a separate `mmproj` file at `Q8_0`
(203 MB; the converter keeps its small tensors in F16/F32).

Result: **1.28 GB + 0.20 GB** (F16 decoder: 3.47 GB), with **one third of the
KL divergence from F16** of Liquid AI's own `Q4_K_M` (1.10 GB).

## The recipe

| Component | Tensors | Type |
|---|---|---|
| Attention, full and sliding (q, k, v, out, output gate; 11 of 24 layers) | `attn_q/k/v/output/gate` | `Q8_0` |
| Token embeddings (tied with the output head) | `token_embd` | `Q8_0` |
| Gated short convolution in/out projections (13 layers) | `shortconv.in_proj/out_proj` | `Q6_K` |
| Feed-forward (24 layers) | `ffn_gate/up/down` | `Q4_K_M` base preset |
| Conv kernels, norms, RoPE mask | `shortconv.conv`, `*_norm`, `rope_freqs` | F32 (untouched) |
| Vision encoder + projector | `mmproj-LFM3-VL-2B-Q8_0.gguf` | `Q8_0` |

Importance matrix: `llama-imatrix`, 200 chunks on `calibration_datav3.txt`.
llama.cpp `08c00f2` (2026-12-15), one L40S.

## Measurements

Against F16, 40 x 512-token chunks with `llama-perplexity`: KL divergence of
the next-token distribution (the closer to 0, the more the quant behaves like
F16) on wikitext-2 test and on held-out Python code, and wikitext perplexity.

| | Size | KLD wikitext | KLD code | PPL wikitext |
|---|---|---|---|---|
| F16 | 3.47 GB | 0 | 0 | 93.30 ± 3.60 |
| **this model, Q4_K_M jang + imatrix** | **1.28 GB** | **0.046** | **0.035** | **93.99 ± 3.62** |
| same recipe, no imatrix | 1.28 GB | 0.055 | 0.041 | — |
| Liquid AI `LFM3-VL-2B-Q4_K_M.gguf` | 1.10 GB | 0.138 | 0.105 | 98.44 ± 3.79 |
| Liquid AI `LFM3-VL-2B-QAD-Q4_0.gguf` | 1.05 GB | — | — | 94.39 ± 3.64 |

A vision model's decoder has a high wikitext perplexity: it is tuned to
answer about images, not to continue prose. Liquid AI's QAD `Q4_0` is trained
for `Q4_0` and is a different trade (smallest file); its KLD was not measured.

Vision check: a drawn red circle and the number 47, asked "What number is
written in the image, and what colour is the circle?" (`llama-mtmd-cli`,
greedy): *"The image shows the number 47 in black, and the circle is red."*

## Usage

**llama.cpp** — needs a build with LFM3-VL support; pass the mmproj and
launch with `--jinja` so the model's own chat template applies:

```bash
llama-server -m lfm3-vl-2b-jang.gguf --mmproj mmproj-LFM3-VL-2B-Q8_0.gguf -ngl 99 --jinja --port 8080
llama-mtmd-cli -m lfm3-vl-2b-jang.gguf --mmproj mmproj-LFM3-VL-2B-Q8_0.gguf --image photo.jpg -p "Describe this image."
```

**Ollama** — the included `Modelfile` (Liquid AI's sampling: temperature
0.1, top_k 50, repetition penalty 1.1) is tested for text only; for images
use llama.cpp.

Read the [base model card](https://huggingface.co/LiquidAI/LFM3-VL-2B) for the
model's scope and limitations, which apply here unchanged.

## Honest notes

- Ollama applies the jinja chat template that `convert_hf_to_gguf.py` stores
  in the GGUF; there is no dedicated LFM3 renderer/parser. If tool-call or
  thinking tokens leak as raw text, use llama.cpp `--jinja`.
- This is imatrix + JANG bit allocation, **not** this account's GPTQ: GPTQ's
  correction is calibrated to a specific quant grid that does not carry over
  to llama.cpp's k-quants. The GPTQ / MLX build is
  [roman220220/LFM3-VL-2B-gptq-mlx-jang](https://huggingface.co/roman220220/LFM3-VL-2B-gptq-mlx-jang).

## Method and code

Pipeline: [rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`lfm2-quant/poc/lfm2_gguf_pipeline.sh` (`VARIANT=lfm3-vl-2b`),
`lfm2-quant/docs/FINDINGS.md`.

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

This is the GGUF build (ollama / llama.cpp). For the MLX build LLMTray runs, see [roman220220/LFM3-VL-2B-gptq-mlx-jang](https://huggingface.co/roman220220/LFM3-VL-2B-gptq-mlx-jang).

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms.

## License

Licensed under the **LFM Open License v1.0**, the same license as the base
model — see [`LICENSE`](LICENSE).

Modified from [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B): converted to GGUF and quantized with an importance matrix and per-tensor types (attention and embeddings `Q8_0`, gated short convolutions `Q6_K`, feed-forward `Q4_K_M`; vision encoder and projector `Q8_0`). The weights and configuration files in this repo are therefore modified versions of the original, not the original files.
