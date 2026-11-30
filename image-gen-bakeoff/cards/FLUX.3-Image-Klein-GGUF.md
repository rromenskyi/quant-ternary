---
license: other
license_name: flux-kommunity-license
license_link: LICENSE.md
extra_gated_heading: "Accept Black Forest Labs' FLUX Kommunity License to access these files"
extra_gated_prompt: >-
  These are GGUF conversions of FLUX.3 Image Klein. The license below is
  **Black Forest Labs' FLUX Kommunity License, not IPSupport's**: by agreeing you
  accept Black Forest Labs' terms (non-commercial use; commercial use of outputs
  only for Qualifying Users under US$5M annual revenue, with content filtering
  and AI-output disclosure) and their
  [Acceptable Use Policy](https://bfl.ai/legal/usage-policy).
  IPSupport grants no license of its own and is not affiliated with or endorsed
  by Black Forest Labs.
extra_gated_button_content: "I agree to Black Forest Labs' FLUX Kommunity License"
base_model:
  - black-forest-labs/flux-3-image-klein
  - black-forest-labs/flux-3-image-klein-base
pipeline_tag: text-to-image
tags:
  - gguf
  - stable-diffusion.cpp
  - flux-3
  - text-to-image
  - image-editing
  - quantized
---

# FLUX.3 Image Klein — GGUF for stable-diffusion.cpp (Q8_0 … Q4_K)

> **License: these files are under Black Forest Labs' FLUX Kommunity License,
> not under a license of IPSupport's.** Access requires accepting Black Forest
> Labs' terms; the rights come from Black Forest Labs, not from us.

[FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein)
(5.6B image transformer, Qwen3-VL-4B text encoder) converted to GGUF with
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s own
converter, for running on GPUs with 8–16 GB: Vulkan (Intel Arc, AMD), CUDA,
Metal. Distilled (16 steps, CFG 1) and base (50 steps, CFG 3.5) transformers,
and the text encoder. Every build was measured against the bf16 original in
the same runtime.

## Files

| File | Size | Peak GPU memory¹ | LPIPS to bf16 ↓ | SSIM ↑ | PSNR |
|---|---|---|---|---|---|
| bf16 original (reference) | 11.1 GB | 17.8 GiB | — | — | — |
| **`flux-3-image-klein-q8_0.gguf`** | **5.99 GB** | **10.4 GiB** | **0.054** | **0.934** | **26.7** |
| `flux-3-image-klein-q6_K.gguf` | 4.67 GB | 9.3 GiB | 0.072 | 0.912 | 24.6 |
| `flux-3-image-klein-q5_K.gguf` | 3.95 GB | 8.8 GiB | 0.123 | 0.852 | 21.3 |
| `flux-3-image-klein-q4_K.gguf` | 3.27 GB | 8.2 GiB | 0.194 | 0.771 | 19.6 |
| `text-encoder-qwen3-vl-4b-q8_0.gguf` | 4.72 GB | (in every row above) | | | |
| `text-encoder-qwen3-vl-4b-q4_K.gguf` | 2.50 GB | 6.5 GiB with the Q4_K transformer | 0.235² | 0.725² | 17.9² |
| `flux-3-image-klein-base-q8_0.gguf` | 5.97 GB | 10.4 GiB | 0.117³ | 0.890³ | 22.9³ |
| `flux-3-image-klein-base-q4_K.gguf` | 3.25 GB | 8.2 GiB | 0.349³ | 0.670³ | 15.2³ |

¹ Whole `sd-cli` process at 1920×1088 with `--offload-to-cpu --vae-tiling`
(text encoder, transformer and VAE decode run one after another), on an
A100. GiB as `nvidia-smi` reports it.
The Q-rows use the Q8_0 text encoder.
Rerun with `--max-vram 15` (a 16 GB card's budget), Q8_0 ran unchanged: 10.4 GiB, 29 s a frame on the A100. Measured on CUDA; on Vulkan (Intel Arc, AMD) not tested.
² Q4_K transformer **and** Q4_K text encoder together.
³ Base model against base bf16 (peak 17.8 GiB), 3 prompts, 50 steps, CFG 3.5:
the base model drifts more than the distilled one, as 50 guided steps add
up the error; use its Q8_0.

**Q8_0 is the one to use**: at the same seed it draws practically the
bf16 picture (LPIPS 0.05), in 10.4 GiB. Lower builds keep the scene and the
quality but move details and poses further from the original; FLUX.3 Klein is
unusually robust to this — even Q4_K keeps the composition. Keep the text
encoder at Q8_0 unless memory is very tight: quantizing it to Q4_K costs more
than going from Q5_K to Q4_K on the transformer.

How it was measured: 12 photographic prompts (period scenes, 1954–2003), seed
1, 16 steps, euler, CFG 1, 1920×1088, through `sd-cli` for every build; each
image compared with the bf16 build's image of the same prompt (LPIPS AlexNet,
SSIM and PSNR on 8-bit RGB). The runtime is deterministic: rerunning bf16
gives byte-identical images, so all differences come from quantization.

## Usage (stable-diffusion.cpp)

```sh
sd-cli \
  --diffusion-model flux-3-image-klein-q8_0.gguf \
  --llm text-encoder-qwen3-vl-4b-q8_0.gguf \
  --vae flux2-vae.safetensors \
  -p "Kodachrome slide photograph from 1954, a kitchen with a yellow Formica table" \
  --cfg-scale 1 --steps 16 --sampling-method euler \
  -W 1920 -H 1088 --offload-to-cpu --vae-tiling
```

The VAE is FLUX.2's autoencoder: `vae/flux2-vae.safetensors` in
[black-forest-labs/flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy)
or `ae.safetensors` in the original repository (not included here). For the
base model use `flux-3-image-klein-base-*.gguf` with `--cfg-scale 3.5 --steps 50`.
stable-diffusion.cpp also runs FLUX.3's image editing with reference images (see
its FLUX.3 docs); that mode was not tested with these files.

## Method and code

Converted with `sd-cli -M convert --type <q8_0|q6_K|q5_K|q4_K>` from
ComfyUI's bf16 repackaging (`flux-3-image-klein-comfy`, transformer and text
encoder). Scripts and full results:
[rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`image-gen-bakeoff/` (`poc/convert_all.sh`, `poc/eval_sdcpp.py`, `docs/FINDINGS.md`).

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms. This is not an official Black Forest Labs release and is
not endorsed by Black Forest Labs.

## License

Licensed under the **FLUX Kommunity License** — see [`LICENSE.md`](LICENSE.md)
and [`NOTICE.md`](NOTICE.md). Use it for non-commercial purposes; commercial
use of outputs is allowed only for Qualifying Users as defined in the
license (annual revenue under US$5M), with content filtering and AI-output
disclosure as it requires.

Modified from [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein)
and [black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base):
the transformers and the text encoder were converted to GGUF and quantized
(Q8_0, Q6_K, Q5_K, Q4_K). The files in this repo are therefore modified
versions of the original, not the original files.
