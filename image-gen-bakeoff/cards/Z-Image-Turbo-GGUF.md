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
| bf16 original (reference) | 12.3 GB | 20.6 GiB | — | — | — |
| **`z-image-turbo-q8_0.gguf`** | **6.54 GB** | **11.8 GiB** | **0.156** | **0.836** | **20.9** |
| `z-image-turbo-q6_K.gguf` | 5.05 GB | 10.4 GiB | 0.388 | 0.662 | 15.1 |
| `z-image-turbo-q4_K.gguf` | 3.47 GB | 9.0 GiB | 0.485 | 0.595 | 13.3 |
| `text-encoder-qwen3-4b-q8_0.gguf` | 4.27 GB | (in every row above) | | | |

¹ Whole `sd-cli` process at 1920×1088 with `--offload-to-cpu --vae-tiling`
(text encoder, transformer and VAE decode run one after another), on an A100.
The quantized rows use the Q8_0 text encoder.
Rerun with `--max-vram 15` (a 16 GB card's budget), Q8_0 ran unchanged: 11.8 GiB, 24 s a frame on the A100. Measured on CUDA; on Vulkan (Intel Arc, AMD) not tested.

Z-Image-Turbo is more sensitive to quantization than FLUX.3 Klein: with 8
sampling steps an early difference is never averaged out. Both halves
matter — separately, at Q8_0:

| Only this part quantized to Q8_0 | LPIPS to bf16 | SSIM |
|---|---|---|
| text encoder (transformer bf16) | 0.080 | 0.906 |
| transformer (text encoder bf16) | 0.123 | 0.866 |
| both (the Q8_0 row above) | 0.156 | 0.836 |

**Use Q8_0.** At the same seed it keeps the bf16 composition with small
changes. Q6_K and Q4_K still give clean, plausible images, but at the same
seed they are different pictures (other poses, other furniture), so they are
for 8 GB cards, not for reproducing a bf16 result.

How it was measured: 6 photographic prompts (period scenes, 1954–1976), seed 1,
8 steps, CFG 1, 1920×1088, through `sd-cli` for every build; each image
compared with the bf16 build's image of the same prompt (LPIPS AlexNet, SSIM
and PSNR on 8-bit RGB). Rerunning bf16 gives byte-identical images: the
differences come from quantization only.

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

Converted with `sd-cli -M convert --type <q8_0|q6_K|q4_K>` from ComfyUI's bf16
repackaging ([Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo):
`z_image_turbo_bf16.safetensors`, `qwen_3_4b.safetensors`). Scripts and full
results: [rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`image-gen-bakeoff/` (`poc/convert_all.sh`, `poc/eval_sdcpp.py`, `docs/FINDINGS.md`).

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
