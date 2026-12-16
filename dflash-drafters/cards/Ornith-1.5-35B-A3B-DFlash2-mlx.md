---
library_name: mlx
license: apache-2.0
pipeline_tag: text-generation
base_model: jzinno/Ornith-1.5-35B-A3B-DFlash2
tags:
- mlx
- speculative-decoding
- draft-model
- dflash2
- ornith
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Ornith 1.5 35B-A3B DFlash 2 drafter — for MLX

> ### ▶ A speculative-decoding drafter for [LLMTray](https://www.ipsupport.us/llmtray/)
> Not a standalone model: a small block drafter that speeds up Ornith 1.5
> 35B-A3B. LLMTray (IPSupport's local AI app for Apple Silicon) pairs it with
> the main model for faster local decoding.
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

The DFlash 2 drafter for [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B)
by [jzinno](https://huggingface.co/jzinno/Ornith-1.5-35B-A3B-DFlash2), here
with the same bf16 weights and config, checked on Apple Silicon with MLX:
**1.05 GB**.

A DFlash 2 drafter (z-lab, [arXiv 2602.06036](https://arxiv.org/abs/2602.06036))
reads the main model's hidden states at 8 of its layers and proposes up to 15
tokens in one pass. The main model checks them all in one forward and keeps
those equal to its own picks. Every emitted token is the main model's own,
so output quality is unchanged and decoding gets faster. Six draft layers,
a 16-token block, a 4096-token window; the embedding and output head are the
main model's.

## Usage

Needs DFlash support from [ipsupport-llc/mlx-lm](https://github.com/ipsupport-llc/mlx-lm)
(stock mlx-lm doesn't have it yet):

```bash
mlx_lm.server \
  --model roman220220/Ornith-1.5-35B-A3B-gptq-mlx-jang-small \
  --draft-model roman220220/Ornith-1.5-35B-A3B-DFlash2-mlx
```

The block length is chosen per step by measured speed. Works with any MLX
build of Ornith 1.5 35B-A3B.

## Measured

Main model [roman220220/Ornith-1.5-35B-A3B-gptq-mlx-jang-small](https://huggingface.co/roman220220/Ornith-1.5-35B-A3B-gptq-mlx-jang-small)
on a MacBook Air M5 with 24 GB, experts read from the SSD as needed
(`--experts-on-disk auto`), greedy, 200 tokens, two rounds:

| | round 1 | round 2 |
|---|---|---|
| plain | 7.1 tok/s | 7.7 tok/s |
| Ornith's own MTP head | 10.0 tok/s | 11.1 tok/s |
| **this drafter** | **10.4 tok/s** | **12.4 tok/s** |

With a fixed 15-token block, 2.7–3.1 drafts are accepted per forward. An 8-
or 4-bit drafter was barely faster and accepted fewer, so it stays bf16.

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

This repository contains a copy of a third-party model, provided **"as is",
without warranty of any kind**, express or implied. IPSupport LLC did not
train the model and is **not responsible for its content, outputs or
behavior, or for any damage, loss or liability** arising from its use. You
are responsible for evaluating the model and for how you use it, including
compliance with applicable laws and with the original model's license and
terms.

## License

Licensed under the **Apache License 2.0**, the same license as the original — see [`LICENSE`](LICENSE).

From [jzinno/Ornith-1.5-35B-A3B-DFlash2](https://huggingface.co/jzinno/Ornith-1.5-35B-A3B-DFlash2): the weights (`model.safetensors`) and `config.json` are the original files, unchanged. This model card is new.
