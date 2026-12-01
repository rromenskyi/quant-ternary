---
license: other
license_name: ltx-2.x-community-license-agreement
license_link: https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x
base_model: Lightricks/LTX-2.5
pipeline_tag: text-to-video
extra_gated_heading: "Accept Lightricks' LTX-2.x Community License to access these files"
extra_gated_prompt: >-
  These are GGUF conversions of LTX-2.5. The license below is **Lightricks'
  LTX-2.x Community License Agreement, not IPSupport's**: by agreeing you accept
  Lightricks' terms, including the use restrictions of its Section 4 and
  Attachment A (free use for entities under US$10M annual revenue; above that,
  a paid license from Lightricks). IPSupport grants no license of its own and is
  not affiliated with or endorsed by Lightricks.
extra_gated_button_content: "I agree to Lightricks' LTX-2.x Community License"
tags:
  - gguf
  - stable-diffusion.cpp
  - ltx-video
  - text-to-video
  - image-to-video
  - quantized
---

# LTX-2.5 (22B distilled) — GGUF for stable-diffusion.cpp (Q8_0 … Q3_K)

> **License: these files are under Lightricks' LTX-2.x Community License, not
> under a license of IPSupport's.** Access requires accepting Lightricks' terms;
> the rights come from Lightricks, not from us.

[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)'s 22B distilled
audio-video transformer and its Gemma 4 12B text encoder (with Lightricks'
projection) converted to GGUF with
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s
converter, **with every norm weight kept in f32**, and measured against bf16
in the same runtime.

## Files

| File | Size | LPIPS to bf16 ↓ | SSIM ↑ | PSNR |
|---|---|---|---|---|
| bf16 original (reference) | 42 GB + 26 GB encoder | — | — | — |
| **`ltx-2.5-22b-distilled-q8_0.gguf`** | **24.2 GB** | **0.142** | **0.842** | **24.2** |
| `ltx-2.5-22b-distilled-q6_K.gguf` | 19.6 GB | 0.168 | 0.806 | 23.4 |
| `ltx-2.5-22b-distilled-q5_K.gguf` | 17.1 GB | 0.207 | 0.773 | 21.9 |
| `ltx-2.5-22b-distilled-q4_K.gguf` | 14.7 GB | 0.251 | 0.746 | 21.2 |
| `ltx-2.5-22b-distilled-q3_K.gguf` | 12.2 GB | 0.344 | 0.672 | 19.1 |
| `gemma4-12b-with-proj-ltx-2.5-q8_0.gguf` | 15.0 GB | 0.099¹ | 0.879¹ | 26.3¹ |
| `gemma4-12b-with-proj-ltx-2.5-q4_K.gguf` | 9.1 GB | 0.385² | 0.609² | 17.8² |
| `ltx25-distilled-t2v.dgl` | | the script the numbers were made with | | |

Transformer rows use the Q8_0 encoder. ¹ Encoder alone at Q8_0 (transformer
bf16). ² Q4_K transformer with the Q4_K encoder.

**Use Q8_0** for both. Down to Q4_K the clips keep the bf16 composition,
motion and look (film stock, grain, color) with smaller details changing; Q3_K
starts to move the scene. The text encoder carries the style of the prompt:
keep it at Q8_0 unless memory forces Q4_K.

**Why "with norm weights in f32" matters.** stable-diffusion.cpp's converter
quantizes 1-D RMSNorm weights along with the matrices unless told otherwise.
A first Q8_0 encoder built that way lost the prompt's period style entirely
(LPIPS 0.68 to bf16 — "archival 16mm film" came out as modern cinema); with
the norms in f32 (`--tensor-type-rules 'norm\.weight$=f32,layer_scalar=f32'`)
the same Q8_0 encoder is at 0.099. These files are the f32-norm builds.

How it was measured: 3 period prompts (16 mm 1961, Super 8 1974, VHS 1994),
seed 1, 97 frames at 960x544, one pass of the distilled schedule (8 steps,
euler ancestral, CFG 1) with stable-diffusion.cpp's DGL
(`ltx25-distilled-t2v.dgl`, included), on an NVIDIA GB10; every 8th frame of
each clip compared with the bf16 clip (LPIPS AlexNet, SSIM, PSNR). Memory on
a 16 GB card was not measured.

## Usage (stable-diffusion.cpp)

The run needs the conv video VAE and the audio VAE from
[Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)
(`vae/ltx-2.5-video-vae-conv-bf16.safetensors`, `vae/ltx-2.5-audio-vae-bf16.safetensors`;
the default video VAE is a diffusion decoder stable-diffusion.cpp does not
implement). Edit the paths and the prompt in the script's `var` block, then:

```sh
sd-cli -M dgl --script ltx25-distilled-t2v.dgl
```

The script writes an AVI with sound. ComfyUI's two-stage workflow (half size,
then Lightricks' x2 latent upscaler and a short refine) gives sharper 1280x704
clips; stable-diffusion.cpp's DGL can do the same (see its LTX docs).

## Method and code

Converted with `sd-cli -M convert --type <type> --tensor-type-rules
'norm\.weight$=f32,layer_scalar=f32'` from Lightricks' bf16 files. Scripts
and results: [rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`image-gen-bakeoff/spark-ltx/` (`ltx_convert.sh`, `ltx_eval.sh`,
`ltx_metrics.py`) and `image-gen-bakeoff/docs/FINDINGS.md`.

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms. This is not an official Lightricks release.

## License

Licensed under **Lightricks' LTX-2.x Community License Agreement** — see
[`LICENSE.txt`](LICENSE.txt), including Section 4 and Attachment A (use
restrictions), which apply to every use of these files.

Modified from [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5):
the 22B distilled transformer and the Gemma 4 12B text encoder (with
projection) were converted to GGUF and quantized (Q8_0, Q6_K, Q5_K, Q4_K,
Q3_K) with norm weights kept in f32. These files were changed by IPSupport LLC;
they are modified versions of the original, not the original files.
