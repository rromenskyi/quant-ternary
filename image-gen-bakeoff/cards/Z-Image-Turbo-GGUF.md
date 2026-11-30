---
license: apache-2.0
base_model: Tongyi-MAI/Z-Image-Turbo
pipeline_tag: text-to-image
tags:
  - gguf
  - stable-diffusion.cpp
  - z-image
  - text-to-image
  - quantized
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Z-Image-Turbo — GGUF for stable-diffusion.cpp (Q8_0, Q6_K, Q4_K)

> ### ▶ GGUF build for stable-diffusion.cpp
> This is the **GGUF** build (stable-diffusion.cpp: Vulkan, CUDA, Metal). If you
> use [LLMTray](https://www.ipsupport.us/llmtray/) — IPSupport's local AI app for
> Apple Silicon, which runs MLX — use the MLX sibling
> [roman220220/z-image-turbo-gptq-mlx-8bit](https://huggingface.co/roman220220/z-image-turbo-gptq-mlx-8bit) instead.
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (6B
diffusion transformer, 8 steps, Qwen3-4B text encoder) converted to GGUF with
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s own
converter, for GPUs with 8–16 GB, and measured against the bf16 original in the
same runtime.

## Files

| File | Size | Peak GPU memory¹ | LPIPS to bf16 ↓ | SSIM ↑ | PSNR |
|---|---|---|---|---|---|
| bf16 original (reference) | 12.3 GB | 20.4 GiB | — | — | — |
| **`z-image-turbo-q8_0.gguf`** | **6.54 GB** | **11.6 GiB** | **0.109** | **0.880** | **23.2** |
| `z-image-turbo-q6_K.gguf` | 5.05 GB | 10.2 GiB | 0.164 | 0.830 | 21.2 |
| `z-image-turbo-q4_K.gguf` | 3.47 GB | 8.8 GiB | 0.336 | 0.701 | 16.7 |
| `text-encoder-qwen3-4b-q8_0.gguf` | 4.27 GB | (in every row above) | | | |

¹ Whole `sd-cli` process at 1920×1088 with `--offload-to-cpu --vae-tiling`
(text encoder, transformer and VAE decode run one after another). The
quantized rows use the Q8_0 text encoder. With `--max-vram 15` (a 16 GB card's
budget) Q8_0 ran unchanged.

**Use Q8_0**; Q6_K is a close second. At the same seed Q8_0 and Q6_K keep the
bf16 composition with small changes; Q4_K keeps the scene but changes more.

**Norm weights are f32 in these files** (updated 2026-11-30).
stable-diffusion.cpp's converter quantizes 1-D norm weights along with the
matrices unless told otherwise; the first upload of this repo had them in
Q8_0 (Q8_0 was then at LPIPS 0.156, Q6_K at 0.388). The files here were
converted again with those tensors kept in f32 and checked: no 1-D tensor is
quantized.

How it was measured: 6 photographic prompts (period scenes, 1954–1976), seed 1,
8 steps, CFG 1, 1920×1088, through `sd-cli` for every build, on an NVIDIA GB10;
each image compared with the bf16 build's image of the same prompt (LPIPS
AlexNet, SSIM and PSNR on 8-bit RGB). stable-diffusion.cpp is deterministic: a
bf16 rerun gives byte-identical images, so the differences are the
quantization's.

## Usage (stable-diffusion.cpp)

```sh
sd-cli \
  --diffusion-model z-image-turbo-q8_0.gguf \
  --llm text-encoder-qwen3-4b-q8_0.gguf \
  --vae ae.safetensors \
  -p "Military archival photograph from 1988, a bunker door in a snowy pine forest" \
  --cfg-scale 1 --steps 8 -W 1920 -H 1088 --offload-to-cpu --vae-tiling
```

The VAE is FLUX.1's autoencoder (`split_files/vae/ae.safetensors` in
[Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo)), not included here.

## Method and code

Converted with `sd-cli -M convert --type <q8_0|q6_K|q4_K>` and `--tensor-type-rules` keeping every norm weight in f32, from ComfyUI's bf16
repackaging ([Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo):
`z_image_turbo_bf16.safetensors`, `qwen_3_4b.safetensors`). Scripts and full
results: [rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`image-gen-bakeoff/` (`spark-ltx/img_convert.sh`, `poc/eval_sdcpp.py`, `docs/FINDINGS.md`).

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

This is the GGUF build (stable-diffusion.cpp). For the MLX build LLMTray runs, see [roman220220/z-image-turbo-gptq-mlx-8bit](https://huggingface.co/roman220220/z-image-turbo-gptq-mlx-8bit).

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms.

## License

Licensed under the **Apache License 2.0**, the same license as the base model — see [`LICENSE`](LICENSE). The base repository declares Apache-2.0 in its metadata but ships no license file, so the standard Apache-2.0 text is included here.

Modified from [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo): the diffusion transformer and the Qwen3-4B text encoder were converted to GGUF and quantized (Q8_0, Q6_K, Q4_K). The files in this repo are therefore modified versions of the original, not the original files.
