---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4
pipeline_tag: image-text-to-text
tags:
  - gguf
  - llama.cpp
  - muse-glimmer
  - meta
  - vision
  - jang
  - imatrix
  - quantized
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Muse Glimmer 1.5 30B — smaller GGUFs and an 8-bit vision mmproj

> ### ▶ Run it locally in [LLMTray for Windows](https://github.com/ipsupport-llc/llmtray-windows)
> **LLMTray — Local AI Runtime for Windows.** Run local models. Serve an
> OpenAI-compatible API. Connect your coding agents and apps. Free, built on
> llama.cpp, runs this GGUF as is (x64 and ARM64); nothing leaves your PC.
> On a Mac, use the MLX sibling
> [roman220220/Muse-Glimmer-1.5-30B-qad-mlx-jang](https://huggingface.co/roman220220/Muse-Glimmer-1.5-30B-qad-mlx-jang)
> in [LLMTray for macOS](https://www.ipsupport.us/llmtray/). Also works with llama.cpp.
>
> [![Get LLMTray from the Microsoft Store](https://img.shields.io/badge/Microsoft_Store-Get_LLMTray-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://apps.microsoft.com/detail/9NPT1456KS29)
> [![Download LLMTray for Windows](https://img.shields.io/badge/Download-LLMTray%20for%20Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/ipsupport-llc/llmtray-windows/releases/latest/download/LLMTray-x64-setup.exe)
> [![Download LLMTray for Mac](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)

**For the full 4-bit model, use Meta's own GGUF.** Meta trained Muse Glimmer
1.5 in 4 bits (quantization-aware distillation), and
[meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
stores those trained weights without loss as Q4_K (15.7 GB). There is nothing
to improve there, so it isn't repeated here.

This repo has what that release doesn't:

| File | Size | What |
|---|---|---|
| `Muse-Glimmer-1.5-30B-IQ3_S-upgate.gguf` | 13.85 GB | MLP gate / up `IQ3_S`, everything else Meta's exact Q4_K |
| `Muse-Glimmer-1.5-30B-IQ3_S-mlp.gguf` | 12.93 GB | all MLP `IQ3_S`, everything else Meta's exact Q4_K |
| `Muse-Glimmer-1.5-30B-IQ3_XXS-mlp.gguf` | 12.28 GB | MLP gate / up `IQ3_XXS`, down `IQ3_S`, everything else Meta's exact Q4_K |
| `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 2.06 GB | vision encoder, 8-bit (images and video) |
| `imatrix-Muse-Glimmer-1.5-30B.gguf` | 27 MB | the importance matrix, for your own builds |

The smaller files are for 16 GB GPUs and machines where 15.7 GB plus context
doesn't fit. The mmproj works with Meta's GGUF too.

## How they were made

`llama-quantize --allow-requantize --pure Q4_K` on Meta's Q4_K with
`--tensor-type` overrides for the MLP: every tensor not overridden (attention,
embeddings, output head) stays byte for byte as Meta trained it; only the
overridden MLP tensors are re-quantized, from those trained weights, with an
importance matrix computed on Meta's Q4_K over 200 × 1024 tokens of
wikitext-2 train (no code: the calibration file had code after the wikitext,
past the 200 chunks).

The mmproj is converted from the BF16 release's vision tower at Q8_0, with the
adapter and vision → text projection from the INT4 release (Meta trained the
projection with the 4-bit language model). Meta's own mmproj uses a
post-training 4/8-bit tower. In MLX, an 8-bit version of the BF16 tower gave
image features much closer to the unquantized tower than Meta's PTQ tower
(cosine 0.998–0.9995 vs 0.953–0.992 on three test images); the Q8_0 mmproj
here wasn't measured that way, only checked on answers (below).

## Measured

Against Meta's Q4_K (the trained model), llama-perplexity, 40 × 1024 tokens:

| file | PPL vs Q4_K, wikitext / code | KL divergence, wikitext / code | same top token, wikitext / code |
|---|---|---|---|
| IQ3_S-upgate | +2.2 % / +2.2 % | 0.028 / 0.029 | 93.4 % / 95.8 % |
| IQ3_S-mlp | +3.3 % / +3.7 % | 0.043 / 0.046 | 91.6 % / 94.5 % |
| IQ3_XXS-mlp | +4.3 % / +5.8 % | 0.061 / 0.067 | 90.0 % / 93.4 % |

With this mmproj, both Meta's Q4_K and `IQ3_S-mlp` transcribed two synthetic
text images exactly (1400×300 and 360×1100) and described a photo correctly.
On a 12-second test video (three coloured scenes with a word each) it gave the
same answer as Meta's mmproj: the scenes in order, with their colours, words
and start times.

## Usage

```bash
llama-server -m Muse-Glimmer-1.5-30B-IQ3_S-mlp.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -ngl 99 --jinja -fa on
```

Needs llama.cpp with Muse Glimmer 1.5 vision (#35153, December 2026) and
`--jinja` for the chat template. Meta's DFlash drafter GGUF is in Meta's repo;
it wasn't tested with these files.

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

This is the GGUF build (ollama / llama.cpp). For the MLX build LLMTray runs, see [roman220220/Muse-Glimmer-1.5-30B-qad-mlx-jang](https://huggingface.co/roman220220/Muse-Glimmer-1.5-30B-qad-mlx-jang).

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms.

## License

Licensed under the **Apache License 2.0**, the same license as the base model — see [`LICENSE`](LICENSE). Meta's [`USAGE_POLICY.md`](USAGE_POLICY.md) is included.

Modified from [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): the MLP tensors of Meta's Q4_K GGUF re-quantized to IQ3_S / IQ3_XXS with an importance matrix, and the vision tower, adapter and projection converted to a Q8_0 mmproj. The weights and configuration files in this repo are therefore modified versions of the original, not the original files.
