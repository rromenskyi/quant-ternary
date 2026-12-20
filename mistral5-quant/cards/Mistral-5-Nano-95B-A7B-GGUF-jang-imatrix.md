---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
pipeline_tag: image-text-to-text
tags:
  - gguf
  - llama.cpp
  - nemochonk
  - mistral
  - moe
  - vision
  - mtp
  - jang
  - imatrix
  - quantized
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Mistral 5 Nano (NemoChonk 95B-A7B) — GGUF, imatrix, vision and MTP

> ### ▶ Run it locally in [LLMTray for Windows](https://github.com/ipsupport-llc/llmtray-windows)
> **LLMTray — Local AI Runtime for Windows.** Run local models. Serve an
> OpenAI-compatible API. Connect your coding agents and apps. Free, built on
> llama.cpp, runs this GGUF as is (x64 and ARM64); nothing leaves your PC.
> Also works with llama.cpp.
>
> [![Get LLMTray from the Microsoft Store](https://img.shields.io/badge/Microsoft_Store-Get_LLMTray-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://apps.microsoft.com/detail/9NPT1456KS29)
> [![Download LLMTray for Windows](https://img.shields.io/badge/Download-LLMTray%20for%20Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/ipsupport-llc/llmtray-windows/releases/latest/download/LLMTray-x64-setup.exe)
> [![Download LLMTray for Mac](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(NemoChonk Nano, Mistral and NVIDIA): a 95.2 B mixture-of-experts model,
6.7 B active per token, with gated DeltaProduct linear-attention layers,
sparse (DSA) attention layers, a latent MoE of 512 experts (10 per token)
and a 3-stream wide residual; text and image input, an MTP head. Mistral
ships the routed experts in MXFP4 (trained with it) and the rest in FP8.

These GGUFs keep the vision encoder and the MTP head:

| File | Size | Routed experts | Everything else |
|---|---|---|---|
| `Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-0000{1,2}-of-00002.gguf` | 55.18 GB | MXFP4, Mistral's own, copied unchanged | Q8_0 |
| `Mistral-5-Nano-95B-A7B-Q3_K.gguf` | 45.70 GB | Q3_K | Q8_0 |
| `Mistral-5-Nano-95B-A7B-Q2_K.gguf` | 36.21 GB | Q2_K | Q8_0 |
| `mmproj-Mistral-5-Nano-95B-A7B-Q8_0.gguf` | 1.83 GB | vision encoder | images |
| `imatrix-Mistral-5-Nano-95B-A7B.gguf` | 0.57 GB | the importance matrix | your own quants |

The routed experts are 49.6 GB of the 59.9 GB in Mistral's precision, so
they are where the size goes. The MXFP4 build is the original model with only
the non-expert weights (FP8 / bf16 in the release) stored as Q8_0. It is split
in two files (Hugging Face's 50 GB limit); llama.cpp loads it from the first.

## Measured

Against the original model (experts MXFP4, the rest bf16 — Mistral's weights
without loss), llama-perplexity, 20 × 1024 tokens:

| file | PPL vs original, wikitext / code | KL divergence, wikitext / code | same top token, wikitext / code |
|---|---|---|---|
| MXFP4 + Q8_0 | +0.01 % / +0.05 % | 0.0017 / 0.0018 | 98.1 % / 99.1 % |
| Q3_K | +5.1 % / +5.5 % | 0.051 / 0.080 | 90.8 % / 93.6 % |
| Q2_K | +25.0 % / +26.9 % | 0.248 / 0.306 | 80.4 % / 85.9 % |

Importance matrix: Mistral's model on 200 × 1024 tokens of wikitext-2 train
(no code: the calibration file had code after the wikitext, past the 200
chunks). It has no data for layer 40's experts (some of the 512 got no
calibration tokens), so those two tensors are quantized without it.

For the 3-bit builds, Q3_K beat IQ3_S clearly at the same size (IQ3_S:
+13.3 % / +10.8 % perplexity, KL 0.129 / 0.150). Mistral's experts were
trained on the MXFP4 grid; Q3_K's uniform levels with a scale per 16
weights seem to follow it better than IQ3_S's lattice.

Checked with llama-server on the MXFP4 build: a photo described correctly and
a text image transcribed exactly through this mmproj; a tool call came back as
a proper `tool_calls` entry; the MTP head (`--spec-type draft-mtp`) had 61 %
of its drafts accepted. Every text file has the MTP head; acceptance on the
Q3_K / Q2_K builds wasn't measured.

## Usage

```bash
llama-server -m Mistral-5-Nano-95B-A7B-Q3_K.gguf \
  --mmproj mmproj-Mistral-5-Nano-95B-A7B-Q8_0.gguf \
  -ngl 99 --jinja -fa on --spec-type draft-mtp
```

Needs llama.cpp with NemoChonk support (December 2026 or later). The chat
template in these files is llama.cpp's community template for Mistral's
tokenizer; Mistral recommends `mistral-common` for exact tokenization. Use
`temperature=1.0`, `top_p=1.0`, `min_p=0.005` (Mistral's recommendation).

Read the [base model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
for the model's scope, reasoning-effort settings and limitations.

## Notes

- **No MLX build here.** The model is large for a Mac (55 GB at its own
  precision) and mlx-lm support is an open pull request, text only.
- **Q2_K is a clear step down** (perplexity +25 %): take it only when the
  Q3_K build doesn't fit.
- Mistral trained the experts in MXFP4; the Q3_K / Q2_K builds re-quantize them.
  Perplexity and KL on short text don't measure long reasoning or agent
  runs: prefer the largest build that fits.

## Method and code

[rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`mistral5-quant/poc/nano_pipeline.sh` (conversion, mmproj, imatrix, builds, KL, split); findings in
`mistral5-quant/docs/FINDINGS.md`.

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

This is the GGUF build (ollama / llama.cpp).

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms.

## License

Licensed under the **Mistral 5 Ecosystem Open-Weight License**, the base
model's license — see [`LICENSE.md`](LICENSE.md). Attribution notice: 2026 -
Mistral. Its section 2 requires a separate commercial license from Mistral
when you or an affiliate run a "Model as a Service" business, or when you and
your affiliates had more than USD 1 billion of revenue in any 12 consecutive
months; read it before you use or serve this model.

Modified from [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview): converted to GGUF with llama.cpp (FP8 and bf16 weights to Q8_0; the MXFP4 routed experts copied in the MXFP4 build and re-quantized to Q3_K / Q2_K with an importance matrix in the others; vision encoder to a Q8_0 mmproj). The weights and configuration files in this repo are therefore modified versions of the original, not the original files.
