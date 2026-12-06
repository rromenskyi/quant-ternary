---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
pipeline_tag: image-text-to-text
library_name: mlx
tags:
  - mlx
  - quantized
  - gptq
  - jang
  - qwen4_moe
  - moe
  - vision
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Qwen4-35B-A3B, GPTQ JANG 8/6/6/4 (MLX)

> ### ▶ Run it locally in [LLMTray](https://www.ipsupport.us/llmtray/)
> **LLMTray — Local AI Runtime for macOS.** Run local models. Serve an
> OpenAI-compatible API. Connect your coding agents and apps. A free, native app
> for Apple Silicon; point it at this model, nothing leaves your Mac. On Windows
> or with llama.cpp, use the GGUF sibling
> [roman220220/Qwen4-35B-A3B-GGUF-jang-imatrix](https://huggingface.co/roman220220/Qwen4-35B-A3B-GGUF-jang-imatrix)
> in [LLMTray for Windows](https://github.com/ipsupport-llc/llmtray-windows).
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) — Qwen's 35 B
mixture-of-experts model (256 routed experts, 8 active, about 3 B parameters per
token), with hybrid linear / sparse attention, hyper-connections, a per-layer
n-gram embedding and a vision encoder — quantized for MLX with **GPTQ and a
per-component bit recipe** (attention 8 / linear attention 6 / shared expert 6 /
routed experts 4 bits): **33.4 GB (34.3 GB with the MTP head) instead of 114 GB, +1.0 % perplexity on text,
+1.8 % on code**. The vision encoder is kept, at 8 bits, and so is the
multi-token-prediction head (GPTQ, 8 bits, 0.9 GB more), for speculative decoding:
**1.2-1.6x faster** generation with 2 drafts.

11.5 GB of that is the n-gram embedding tables (41 GB in bf16, here 4-bit). They
are lookups, a few rows per token: with the
[ipsupport-llc/mlx-lm](https://github.com/ipsupport-llc/mlx-lm) fork they can stay
on disk, memory-mapped (`--mmap-lookup-tables`), which leaves about 22 GB of
weights in memory.

## The recipe

Bits by component, the same in every layer, GPTQ-calibrated (Hessian error
compensation on MLX's affine grid). Each routed expert is calibrated on the
tokens the router sends to it, and the MLX files carry GPTQ's own codes, scales
and biases.

| Component | Bits (group 64) | Size |
|---|---|---|
| Routed experts (256 per layer, 8 active; gate, up, down) | 4 | 18.1 GB |
| N-gram embedding tables (per-layer embedding; round-to-nearest) | 4 | 11.5 GB |
| Full attention (q, k, v, o, QSA indexer; 10 of 40 layers) | 8 | |
| Gated DeltaNet linear attention (in_proj_qkv, in_proj_z, out_proj; 30 layers) | 6 | |
| Shared expert (gate, up, down) | 6 | |
| Per-layer embedding projections (key, value) | 8 | |
| Hyper-connection mixers, router, shared-expert gate, delta-rule gates | bf16 | |
| Embeddings and output head (untied; round-to-nearest) | 8 | 1.1 GB |
| Vision encoder (patch and position embeddings bf16) | 8 | 0.6 GB |
| MTP head (one layer; its mixers, router and shared-expert gate bf16), in `model-mtp.safetensors` | 8 | 0.9 GB |

The rows without a size add up to 2.0 GB. Calibration: 128 chunks of 512 tokens,
half wikitext-2 train and half Python source code, layer by layer (each layer on
the outputs of the already-quantized ones), on one A100. Each routed expert saw
about a thousand tokens on average.

The MTP head is calibrated the same way, on the outputs of this build's own
quantized layers (the hyper-connection streams before the final mixer) for the same
128 chunks.

## Measurements

Perplexity, 40 × 512 tokens, on English text (wikitext-2 test) and on Python code
(the Python standard library, which the calibration didn't use):

| | Size | PPL text | vs bf16 | PPL code | vs bf16 |
|---|---|---|---|---|---|
| bf16 (HF transformers) | 114 GB | 9.036 | — | 2.408 | — |
| **this model (MLX)** | **33.4 GB** | **9.130** | **+1.0 %** | **2.450** | **+1.8 %** |

MLX's own re-quantization of the calibrated weights would have changed 17.7 % of
the packed code words (GPTQ's error feedback leaves group extremes unused, and MLX
re-derives the grid from min / max); the files carry GPTQ's codes instead.

## Speculative decoding (MTP)

The base model's multi-token-prediction layer drafts the next tokens; the model checks
them in one forward pass and keeps the ones it would have generated itself, so the
output is the same as without drafts. With the
[ipsupport-llc/mlx-lm](https://github.com/ipsupport-llc/mlx-lm) fork that has the Qwen4
head ([#71](https://github.com/ipsupport-llc/mlx-lm/pull/71)), `mlx_lm.generate` and
`mlx_lm.server` use it on their own; older versions load the model without it.

Share of first drafts accepted, greedy, continuing held-out text: **66 %** on English
text (wikitext-2), **83 %** on Python. The head in bf16 or rounded to nearest at 8 bits
gives the same numbers.

Generation speed, tokens/s, 256 tokens after the prompt, median of two runs, on an
NVIDIA A100 with `mlx[cuda]` (MLX's CUDA backend; a Mac will differ):

| Drafts per step | code | prose | reasoning |
|---|---|---|---|
| none | 21.3 | 21.2 | 20.7 |
| 1 | 28.2 | 24.7 | 28.0 |
| **2** | **30.3** | **26.3** | **33.3** |
| 3 | 24.9 | 23.4 | 29.5 |
| adaptive, up to 3 | 28.5 | 26.9 | 30.9 |

Speed and memory on a Mac weren't measured for this build yet. These are
language-modelling numbers; the benchmarks on the base model's card are Qwen's,
for the bf16 model, and weren't re-run on this quantization.

## Vision

On a test image the MLX encoder's features match HF transformers' at cosine 0.992
(mean over tokens; the same encoder in bf16 gives 0.994), and the model describes
the image correctly: "A yellow rectangle sits on a blue background, with a red
circle overlapping its lower-right corner."

Image input needs the [ipsupport-llc/mlx-lm](https://github.com/ipsupport-llc/mlx-lm)
fork at `bcb039c` or later (Qwen4 vision encoder, image positions, preprocessing);
stock `mlx-lm` loads this model text-only.

## Usage

```bash
pip install "git+https://github.com/ipsupport-llc/mlx-lm.git"
mlx_lm.generate --model roman220220/Qwen4-35B-A3B-gptq-mlx-jang \
  --prompt "Write a Python function that parses ISO-8601 dates." --max-tokens 4096
mlx_lm.server --model roman220220/Qwen4-35B-A3B-gptq-mlx-jang --port 8080
```

Qwen ships the chat format as Python (`encoding_qwen4.py`); this repo adds the
Jinja version llama.cpp's converter uses as `chat_template.jinja`. Thinking is on
by default; Qwen's sampling: thinking temperature 1.0, top_p 0.95, top_k 20;
non-thinking temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5. Read the
[base model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) for its intended use
and limitations, which apply here unchanged.

## Method and code

Pipeline, scripts and measurements:
[rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`qwen35-quant/` (`poc/qwen35_mlx_pipeline.sh VARIANT=qwen4-35b` and the scripts it
runs).

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

Runs in LLMTray as a chat model, with vision.

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms.

## License

Licensed under the **Apache License 2.0**, the same license as the base model —
see [`LICENSE`](LICENSE).

Modified from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B):
quantized with GPTQ (8/6/6/4 bits by component; n-gram tables 4-bit, embeddings,
output head and vision encoder 8-bit; the multi-token-prediction layer GPTQ 8-bit) and
converted to MLX; a Jinja chat template added. The weights and configuration files in
this repo are therefore modified versions of the original, not the original files.
