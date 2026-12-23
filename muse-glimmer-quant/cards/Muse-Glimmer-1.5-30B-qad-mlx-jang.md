---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4
pipeline_tag: image-text-to-text
library_name: mlx
tags:
  - mlx
  - quantized
  - qad
  - jang
  - muse-glimmer
  - meta
  - vision
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Muse Glimmer 1.5 30B — Meta's QAD INT4 weights in MLX, with vision

> ### ▶ Run it locally in [LLMTray](https://www.ipsupport.us/llmtray/)
> A free, native macOS app for local AI on Apple Silicon — chat, images,
> music, agents and an OpenAI-compatible API. Point it at this model; nothing
> leaves your Mac.
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

Meta trained a 4-bit version of [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
with quantization-aware distillation and published it as
[meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4),
in a packed format no runtime loads directly. This repo is that model for MLX:
the trained 4-bit codes are copied as they are, not re-quantized. The vision
tower is added in 8-bit. **16.9 GB** (text 14.8 GB, vision 2.1 GB).

The DFlash 2 drafter that goes with it:
[roman220220/Muse-Glimmer-1.5-30B-DFlash2-mlx](https://huggingface.co/roman220220/Muse-Glimmer-1.5-30B-DFlash2-mlx).
GGUF builds for llama.cpp:
[roman220220/Muse-Glimmer-1.5-30B-GGUF-jang-imatrix](https://huggingface.co/roman220220/Muse-Glimmer-1.5-30B-GGUF-jang-imatrix).

## How it was made

| Part | Here | Notes |
|---|---|---|
| Language model (attention, MLP, embeddings, output head) | 4-bit affine, group 128 | Meta's trained codes copied unchanged. Meta's group of 256 becomes two MLX groups of 128 with the same scale and offset; MLX's bias is offset × scale |
| Norms | bf16 | as shipped |
| Vision tower (50-layer ViT) | 8-bit RTN, group 64 | from the BF16 release; `patch_embedding` bf16 |
| Vision adapter, vision → text projection | bf16 | from the INT4 release (Meta trained the projection with the INT4 language model) |

Meta's packing (two codes per byte, low nibble first) read as little-endian
uint32 is MLX's 4-bit packing, so the codes are a byte copy. The only rounding
is the scale and bias, stored as bf16 so that any MLX runtime runs the model
as usual.

## Measured

Against the exact trained model (Meta's dequantization formula, dense bf16),
16 windows of 1024 tokens each:

| | trained model PPL | this repo PPL | KL divergence (mean) | same top token |
|---|---|---|---|---|
| wikitext-2 | 6.930 | 6.924 | 0.0013 | 98.7 % |
| Python code | 1.944 | 1.947 | 0.0012 | 99.3 % |

Re-quantizing the dequantized weights at a smaller group instead costs +3.1
to +3.7 % perplexity by Meta's own measurement.

Vision, as cosine similarity of the image features against the unquantized
tower (mean / min over image tokens):

| tower | photo 640×480 | wide text 1400×300 | tall list 360×1100 |
|---|---|---|---|
| this repo (8-bit) | 0.998 / 0.89 | 0.9995 / 0.98 | 0.999 / 0.95 |
| the INT4 release's own tower (4/8-bit, post-training) | 0.953 / 0.24 | 0.992 / 0.68 | 0.975 / 0.36 |

Through `mlx_lm.server` with image requests the model transcribed both text
images exactly and described the photo correctly, and its prompts had the same
token counts as llama.cpp with Meta's GGUF.

## Usage

Needs [ipsupport-llc/mlx-lm](https://github.com/ipsupport-llc/mlx-lm) with
PR #78 (Glimmer 1.5's vision position layout, DFlash on sliding-window
models):

```bash
pip install git+https://github.com/ipsupport-llc/mlx-lm.git@main
mlx_lm.server --model roman220220/Muse-Glimmer-1.5-30B-qad-mlx-jang \
  --draft-model roman220220/Muse-Glimmer-1.5-30B-DFlash2-mlx
```

Images go in OpenAI-style `image_url` parts, videos in `video_url` parts
(`data:video/mp4;base64,...`). Reasoning effort is a chat-template
argument (`low`, `medium`, `high`, `xhigh`; default `xhigh`). Read the
[base model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) for
the model's scope, tool-calling format and limitations.

## Notes

- **Video works** with the fork (PR #78): `video_url` parts with a base64
  video, decoded with PyAV or ffmpeg; 2 frames per second, frame pairs,
  2×2-pooled features and per-pair time stamps as in the reference. On two
  test videos the MLX build and llama.cpp with Meta's GGUF built prompts of
  the same length and gave the same answers (scene order, colours, words and
  start times). A request is capped at 16,384 video tokens; longer videos
  are sampled more sparsely.
- **Stock mlx-lm reads the image position table in the 1.0 layout** (height
  and width swapped), which degrades images noticeably (feature cosine about
  0.9). Use the fork until this lands upstream.
- Meta trained the model with 8-bit activations and a 4-bit KV cache on the
  13 global layers. MLX runs bf16 activations and a bf16 cache, as Meta's own
  GGUF does in llama.cpp.
- Through `mlx_lm.server` a tool call came back as a proper `tool_calls`
  entry, with and without the drafter.
- Not timed on a Mac yet.

## Method and code

[rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`muse-glimmer-quant/poc/int4_to_mlx.py` (repack), `kl_mlx.py`,
`vis_check.py`, `muse15_pipeline.sh`; findings in
`muse-glimmer-quant/docs/FINDINGS-1.5.md`.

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

Licensed under the **Apache License 2.0**, the same license as the base model — see [`LICENSE`](LICENSE). Meta's [`USAGE_POLICY.md`](USAGE_POLICY.md) is included.

Modified from [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): the packed INT4 language model converted to MLX's 4-bit format (codes unchanged, scales regrouped and stored as bf16), the vision tower from the BF16 release quantized to 8-bit, converted to MLX. The weights and configuration files in this repo are therefore modified versions of the original, not the original files.
