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
| bf16 original (reference) | 11.1 GB | 17.6 GiB | — | — | — |
| **`flux-3-image-klein-q8_0.gguf`** | **5.99 GB** | **10.2 GiB** | **0.046** | **0.945** | **28.3** |
| `flux-3-image-klein-q6_K.gguf` | 4.67 GB | 9.3 GiB | 0.072³ | 0.912³ | 24.6³ |
| `flux-3-image-klein-q5_K.gguf` | 3.95 GB | 8.8 GiB | 0.123³ | 0.852³ | 21.3³ |
| `flux-3-image-klein-q4_K.gguf` | 3.27 GB | 8.0 GiB | 0.219 | 0.750 | 19.6 |
| `text-encoder-qwen3-vl-4b-q8_0.gguf` | 4.7 GB | (in every row above) | | | |
| `text-encoder-qwen3-vl-4b-q4_K.gguf` | 2.5 GB | 6.3 GiB with the Q4_K transformer | 0.215² | 0.744² | 18.8² |
| `flux-3-image-klein-base-q8_0.gguf` | 5.97 GB | 10.4 GiB | 0.117⁴ | 0.890⁴ | 22.9⁴ |
| `flux-3-image-klein-base-q4_K.gguf` | 3.25 GB | 8.2 GiB | 0.349⁴ | 0.670⁴ | 15.2⁴ |

¹ Whole `sd-cli` process at 1920×1088 with `--offload-to-cpu --vae-tiling`
(text encoder, transformer and VAE decode run one after another). The
transformer rows use the Q8_0 text encoder. With `--max-vram 15` (a 16 GB
card's budget) Q8_0 ran unchanged.
² Q4_K transformer **and** Q4_K text encoder together.
³ Measured on the first build of these files (before the update below, with
the earlier encoder; 12 prompts, A100).
⁴ Base model against base bf16, 3 prompts, 50 steps, CFG 3.5, with the earlier
encoder: the guided 50-step base drifts more than the distilled model.

**Q8_0 is the one to use**: at the same seed it draws practically the bf16
picture (LPIPS 0.05) in about 10 GiB. Lower builds keep the scene and the
quality but move details and poses further from the original; FLUX.3 Klein's
transformer is unusually robust — even Q4_K keeps the composition.

**Text encoder updated 2026-11-30: norm weights in f32.** stable-diffusion.cpp's
converter quantizes 1-D norm weights along with the matrices unless told
otherwise. The transformer kept its norms in BF16 anyway (its Q8_0 files are
byte-identical to the first upload; the K-quant files were rebuilt too), but
the Qwen3-VL encoder had them in Q8_0. Every file here was converted again with
each 1-D tensor in f32 and checked; with them Q8_0 went from LPIPS 0.054 to 0.046 and Q4_K + Q4_K encoder
from 0.235 to 0.215.

How it was measured: photographic prompts (period scenes, 1954–2003), seed 1,
16 steps, euler, CFG 1, 1920×1088, through `sd-cli` for every build; each image
compared with the bf16 build's image of the same prompt (LPIPS AlexNet, SSIM
and PSNR on 8-bit RGB). Current rows: 6 prompts on an NVIDIA GB10; rows marked
³: 12 prompts on an A100. The runtime is deterministic: rerunning bf16 gives
byte-identical images, so all differences come from quantization.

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

Converted with `sd-cli -M convert --type <q8_0|q6_K|q5_K|q4_K>` (encoders with every
1-D tensor kept in f32 via `--tensor-type-rules`) from ComfyUI's bf16 repackaging (`flux-3-image-klein-comfy`, transformer and text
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
