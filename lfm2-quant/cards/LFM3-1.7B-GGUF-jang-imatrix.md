---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM3-1.7B
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - lfm3
  - liquid
  - imatrix
  - jang
  - quantized
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# LFM3-1.7B — GGUF, imatrix + JANG-mixed

> ### ▶ GGUF build for ollama / llama.cpp
> This is the **GGUF** build (ollama / llama.cpp, CPU, CUDA, Vulkan). If you use
> [LLMTray](https://www.ipsupport.us/llmtray/) — IPSupport's local AI app for
> Apple Silicon, which runs MLX — use the MLX sibling
> [roman220220/LFM3-1.7B-gptq-mlx-jang](https://huggingface.co/roman220220/LFM3-1.7B-gptq-mlx-jang) instead.
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

A GGUF quantization of
[LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) — Liquid AI's
1.7B text model for local agents (256K context). Its decoder is a
"tri-hybrid": gated short convolutions in 13 of 24 layers, full GQA attention
in 6 and sliding-window attention (256 tokens) in 5, each attention layer with
a per-head output gate. Two changes from a stock `Q4_K_M`:

1. **imatrix computed on a broad real corpus** (bartowski's
   `calibration_datav3` — code, prose, facts, multilingual).
2. **JANG-mixed precision**: the 11 attention layers (q, k, v, output and the
   output gate) and the tied embeddings at `Q8_0`, the 13 short-convolution
   layers' in/out projections at `Q6_K`, the feed-forward at the `Q4_K_M` base
   preset.

Result: **1.28 GB** (F16: 3.47 GB), with **less than half the KL divergence
from F16** of Liquid AI's own `Q4_K_M` (1.10 GB).

## The recipe

| Component | Tensors | Type |
|---|---|---|
| Attention, full and sliding (q, k, v, out, output gate; 11 of 24 layers) | `attn_q/k/v/output/gate` | `Q8_0` |
| Token embeddings (tied with the output head) | `token_embd` | `Q8_0` |
| Gated short convolution in/out projections (13 layers) | `shortconv.in_proj/out_proj` | `Q6_K` |
| Feed-forward (24 layers) | `ffn_gate/up/down` | `Q4_K_M` base preset |
| Conv kernels, norms, RoPE mask | `shortconv.conv`, `*_norm`, `rope_freqs` | F32 (untouched) |

Importance matrix: `llama-imatrix`, 200 chunks on `calibration_datav3.txt`.
llama.cpp `08c00f2` (2026-12-15), one L40S.

## Measurements

Against F16, 40 x 512-token chunks with `llama-perplexity`: KL divergence of
the next-token distribution (the closer to 0, the more the quant behaves like
F16) on wikitext-2 test and on held-out Python code, and wikitext perplexity.

| | Size | KLD wikitext | KLD code | PPL wikitext |
|---|---|---|---|---|
| F16 | 3.47 GB | 0 | 0 | 20.03 ± 0.63 |
| **this model, Q4_K_M jang + imatrix** | **1.28 GB** | **0.045** | **0.028** | 20.74 ± 0.65 |
| same recipe, no imatrix | 1.28 GB | 0.055 | 0.033 | 20.31 ± 0.64 |
| Liquid AI `LFM3-1.7B-Q4_K_M.gguf` | 1.10 GB | 0.119 | 0.067 | 20.32 ± 0.64 |
| Liquid AI `LFM3-1.7B-QAD-Q4_0.gguf` | 1.05 GB | — | — | 25.30 ± 0.83 |

KL divergence is the measure we chose by: wikitext perplexity is noisy on a
chat model and can move either way (here the imatrix build has the higher
PPL but the lower KLD on both texts). Liquid AI's QAD `Q4_0` is trained for
`Q4_0` and is a different trade (smallest file); its KLD was not measured.

## Usage

**Ollama** — the included `Modelfile` sets Liquid AI's recommended sampling
(temperature 0.1, top_k 50, repetition penalty 1.1):

```bash
curl -L -o Modelfile https://huggingface.co/roman220220/LFM3-1.7B-GGUF-jang-imatrix/resolve/main/Modelfile
ollama create lfm3-1.7b-jang -f Modelfile
ollama run lfm3-1.7b-jang
```

**llama.cpp** — needs a build with LFM3 support; launch with `--jinja` so the
model's own chat template (tools, thinking) applies:

```bash
llama-server -m lfm3-1.7b-jang.gguf -ngl 99 --jinja --port 8080
```

Read the [base model card](https://huggingface.co/LiquidAI/LFM3-1.7B) for the
model's scope and limitations, which apply here unchanged.

## Honest notes

- Ollama applies the jinja chat template that `convert_hf_to_gguf.py` stores
  in the GGUF; there is no dedicated LFM3 renderer/parser. If tool-call or
  thinking tokens leak as raw text, use llama.cpp `--jinja`.
- This is imatrix + JANG bit allocation, **not** this account's GPTQ: GPTQ's
  correction is calibrated to a specific quant grid that does not carry over
  to llama.cpp's k-quants. The GPTQ / MLX build is
  [roman220220/LFM3-1.7B-gptq-mlx-jang](https://huggingface.co/roman220220/LFM3-1.7B-gptq-mlx-jang).

## Method and code

Pipeline: [rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`lfm2-quant/poc/lfm2_gguf_pipeline.sh` (`VARIANT=lfm3-1.7b`),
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

This is the GGUF build (ollama / llama.cpp). For the MLX build LLMTray runs, see [roman220220/LFM3-1.7B-gptq-mlx-jang](https://huggingface.co/roman220220/LFM3-1.7B-gptq-mlx-jang).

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

Modified from [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B): converted to GGUF and quantized with an importance matrix and per-tensor types (attention and embeddings `Q8_0`, gated short convolutions `Q6_K`, feed-forward `Q4_K_M`). The weights and configuration files in this repo are therefore modified versions of the original, not the original files.
