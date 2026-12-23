---
library_name: mlx
license: apache-2.0
pipeline_tag: text-generation
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4-assistant
tags:
- mlx
- speculative-decoding
- draft-model
- dflash2
- muse-glimmer
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Muse Glimmer 1.5 30B DFlash 2 drafter — for MLX

> ### ▶ A speculative-decoding drafter for [LLMTray](https://www.ipsupport.us/llmtray/)
> Not a standalone model: a small block drafter for speculative decoding
> with Muse Glimmer 1.5 30B, which LLMTray (IPSupport's local AI app for
> Apple Silicon) pairs with the main model. Its speed-up on a Mac isn't
> measured yet.
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

Meta's DFlash 2 drafter for Muse Glimmer 1.5,
[meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)
(trained against the INT4 model, 4-bit quantization-aware), with its packed
codes copied into MLX's 4-bit format: **1.79 GB**. Pair it with
[roman220220/Muse-Glimmer-1.5-30B-qad-mlx-jang](https://huggingface.co/roman220220/Muse-Glimmer-1.5-30B-qad-mlx-jang).

A DFlash 2 drafter (z-lab, [arXiv 2602.06036](https://arxiv.org/abs/2602.06036))
reads the main model's hidden states at 5 of its layers (outputs of layers
1, 13, 25, 37, 49) and proposes up to 15 tokens in one pass. The main model
checks them in one forward and keeps those equal to its own picks, so every
emitted token is the main model's own. Five draft layers with 2048-token
sliding windows; the embedding and output head are the main model's.

## Usage

Needs [ipsupport-llc/mlx-lm](https://github.com/ipsupport-llc/mlx-lm) with
PR #78: Glimmer uses 2048-token sliding windows in 39 of its 52 layers, and
the fork's DFlash couldn't roll those back once they filled before it.

```bash
mlx_lm.server \
  --model roman220220/Muse-Glimmer-1.5-30B-qad-mlx-jang \
  --draft-model roman220220/Muse-Glimmer-1.5-30B-DFlash2-mlx
```

## Measured

Greedy, 400 tokens, MLX on an NVIDIA A100 (not yet timed on a Mac):

| prompt | tokens from the drafter |
|---|---|
| write a Python function with tests | 66 % |
| explain hash-map collisions | 59 % |
| a 3,224-token prompt (past the window) | 60 % |

Through `mlx_lm.server` with the drafter, 91 of 149 tokens of a tool-calling
reply came from it. Requests with images or video decode without the drafter (the
fork's DFlash doesn't take image embeddings yet).

Greedy output with the drafter matched greedy output without it until a
bf16 near-tie (both candidates were the main model's top two, 0.25–0.375
logits apart), where a batched and a one-token forward round differently.

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

LLMTray pairs this drafter with the main model for faster local decoding.

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms.

## License

Licensed under the **Apache License 2.0**, the same license as the original — see [`LICENSE`](LICENSE). Meta's [`USAGE_POLICY.md`](USAGE_POLICY.md) is included.

Modified from [meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant): the packed INT4 weights converted to MLX's 4-bit format (codes unchanged, scales regrouped and stored as bf16), converted to MLX. The weights and configuration files in this repo are therefore modified versions of the original, not the original files.
