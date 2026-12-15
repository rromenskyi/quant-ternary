---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM3-VL-2B
pipeline_tag: image-text-to-text
library_name: mlx
tags:
  - mlx
  - quantized
  - gptq
  - jang
  - lfm3
  - liquid
  - vision
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# LFM3-VL-2B, GPTQ JANG 8/6/4 (MLX), vision kept

> ### ▶ Run it locally in [LLMTray](https://www.ipsupport.us/llmtray/)
> A free, native macOS app for local AI on Apple Silicon — chat, images,
> music, agents and an OpenAI-compatible API. Point it at this model; nothing
> leaves your Mac.
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

[LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) — Liquid
AI's 2B vision-language model (an LFM3-1.7B-class decoder and a 14-layer
vision encoder of gated 3x3 convolutions and attention, 2 x 2 patches merged
into one token) — quantized for MLX with **GPTQ and a per-component bit
recipe**, image input included: **1.56 GB instead of 3.84 GB, +0.7 %
perplexity on text, +3.1 % on code**, image features at cosine 0.998–0.999 to
the original.

## The recipe

Bits by component, the decoder GPTQ-calibrated (Hessian error compensation,
layer by layer on the outputs of the already-quantized layers) on MLX's exact
affine grid, group 32: the integer codes GPTQ chose are written into the MLX
files as they are, not re-rounded by `mlx_lm.convert`. Calibration: 128 × 512
tokens, wikitext-2 train mixed with Python source code, on one L40S.

| Component | Bits | Parameters |
|---|---|---|
| Attention (q, k, v, out, output gate; 11 of 24 layers) | 8 (group 32) | 0.12 B |
| Gated short convolution (in_proj, out_proj; 13 layers) | 6 (group 32) | 0.22 B |
| MLP (w1, w3, w2; 24 layers) | 4 (group 32) | 1.13 B |
| Embeddings (tied with the output head; round-to-nearest) | 8 (group 32) | 0.26 B |
| Vision encoder layers (14; round-to-nearest) | 8 (group 32) | 0.16 B |
| Vision patchifier, projector (2-layer MLP) | bf16 | 0.03 B |
| Conv kernels, norms | bf16 | < 0.001 B |

## Measurements

Text: perplexity on wikitext-2 test and on held-out Python code (standard
library), 40 × 512 tokens each, every row in MLX.

| | Size | PPL text | vs bf16 | PPL code | vs bf16 |
|---|---|---|---|---|---|
| bf16 (original) | 3.84 GB | 148.30 | — | 14.726 | — |
| **this model** | **1.56 GB** | **149.39** | **+0.7 %** | **15.175** | **+3.1 %** |
| same, group 64, whole vision 8-bit (not published) | 1.42 GB | 152.22 | +2.6 % | 15.178 | +3.1 % |
| [LiquidAI/LFM3-VL-2B-MLX-4bit](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) (group 32, vision bf16) | 1.59 GB | 150.30 | +1.4 % | 15.119 | +2.7 % |

(A vision model's decoder has a high wikitext perplexity: it is tuned to
answer about images, not to continue prose.) Against Liquid AI's own 4-bit
build: smaller, better on text, slightly worse on code.

Images: against HF transformers in fp32 on three test images (two photos and
a small image), as Qwen-style patch grids capped at 1 MP. The expanded image
tokens and patch grids are identical to HF's for all three; the projected
image features (cosine per image token, mean):

| | Photo 1 | Photo 2 | Small image |
|---|---|---|---|
| bf16 in MLX | 0.9993 | 0.9993 | 0.9998 |
| **this model** | **0.9982** | **0.9986** | **0.9989** |
| whole vision at 8-bit (not published) | 0.978 | 0.981 | 0.984 |

With the patchifier and projector also at 8-bit, single image tokens fell to
cosine 0.25–0.47; keeping those two in bf16 (0.03 B parameters) fixes it.
Greedy answers to "Describe this image in two sentences." describe the
content correctly, e.g. *"a central pink cosmos flower in sharp focus, with a
bumblebee (black and yellowish/tan body) sitting in its…"*. (HF's own fp32
greedy generation from the checkpoint's remote code degenerated to empty
lines on this setup, so features, not answers, are the reference here.)

## Usage

LFM3-VL needs the [ipsupport-llc/mlx-lm](https://github.com/ipsupport-llc/mlx-lm)
fork (LFM3-VL vision encoder, projector and image inputs); stock `mlx-lm`
does not load `lfm3_vl` checkpoints. Liquid AI's settings: temperature
**0.1**, top_k 50, repetition penalty 1.1.

```bash
pip install "git+https://github.com/ipsupport-llc/mlx-lm.git"
mlx_lm.server --model roman220220/LFM3-VL-2B-gptq-mlx-jang --port 8080
```

Then send images as OpenAI chat `image_url` parts (data URLs). Images are
resized to a multiple of 32 pixels and capped at 1 megapixel (the checkpoint
allows 16.7 MP; the cap keeps prefill short), then cut into 16 px patches.

Speed was not measured on a Mac for this release.

Read the [base model card](https://huggingface.co/LiquidAI/LFM3-VL-2B) for
the model's scope and limitations, which apply here unchanged.

## Method and code

Pipeline, scripts and measurements:
[rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`lfm2-quant/` (`poc/lfm2_mlx_pipeline.sh` with `VARIANT=lfm3-vl-2b`,
`poc/gptq_lfm2.py`, `poc/convert_lfm2.py`, `poc/check_lfm2.py`,
`poc/check_vl_lfm2.py`, `results/LFM3-VL-2B.json`, `docs/FINDINGS.md`).

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

The GGUF build (ollama / llama.cpp, with an mmproj) is [roman220220/LFM3-VL-2B-GGUF-jang-imatrix](https://huggingface.co/roman220220/LFM3-VL-2B-GGUF-jang-imatrix).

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

Modified from [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B): the decoder quantized with GPTQ to 8-bit attention, 6-bit convolution and 4-bit MLP weights, the embeddings and the vision encoder layers to 8-bit (patchifier and projector kept bf16), and converted to MLX. The weights and configuration files in this repo are therefore modified versions of the original, not the original files.
