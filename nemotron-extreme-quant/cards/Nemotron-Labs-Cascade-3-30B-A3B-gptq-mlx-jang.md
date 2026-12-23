---
license: other
license_name: openmdw-1.1
license_link: LICENSE
base_model: nvidia/Nemotron-Labs-Cascade-3-30B-A3B
pipeline_tag: text-generation
library_name: mlx
tags:
  - mlx
  - quantized
  - nemotron
  - nemotron_h
  - mixture-of-experts
  - agentic-coding
  - tool-use
  - gptq
  - jang
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Nemotron-Labs Cascade-3 30B-A3B — MLX, GPTQ JANG, 22 GB

> ### ▶ Run it locally in [LLMTray](https://www.ipsupport.us/llmtray/)
> A free, native macOS app for local AI on Apple Silicon — chat, images,
> music, agents and an OpenAI-compatible API. Point it at this model; nothing
> leaves your Mac.
>
> [![Download LLMTray](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)
> [![GitHub stars](https://img.shields.io/github/stars/ipsupport-llc/llmtray?style=for-the-badge&logo=github)](https://github.com/ipsupport-llc/llmtray)

NVIDIA's [Nemotron-Labs Cascade-3 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
is a mixture-of-experts model (30B parameters, about 3B active per token) for
agentic coding: software engineering, terminal use, tool calls. It mixes Mamba,
attention and expert layers and takes up to 1M tokens of context. Text only.

This is the larger of our two MLX builds. The weights take 22.3 GB: tight on a
32 GB Mac, where macOS lets the GPU use roughly three quarters of the memory by
default, comfortable from 48 GB.

## Measured

Against the BF16 model in MLX, 20 × 512 tokens each of wikitext-2 test and
Python standard library code:

| Text | PPL, BF16 | PPL, this build | KL | Same top token |
|---|---|---|---|---|
| wikitext | 6.404 | 6.463 (+0.9 %) | 0.039 | 91.2 % |
| code | 3.742 | 3.761 (+0.5 %) | 0.027 | 94.1 % |

For 24 GB Macs there is a 17 GB build, at +7 to +8 % perplexity:
[Nemotron-Labs-Cascade-3-30B-A3B-gptq-mlx-jang-small](https://huggingface.co/roman220220/Nemotron-Labs-Cascade-3-30B-A3B-gptq-mlx-jang-small).

It also solved two small arithmetic prompts, fixed an off-by-one bug and made a
correct tool call. That is a smoke test: no benchmarks were run on this build,
and NVIDIA's scores are for BF16. Speed on a Mac is not measured yet.

## Usage

```bash
pip install mlx-lm
mlx_lm.server --model roman220220/Nemotron-Labs-Cascade-3-30B-A3B-gptq-mlx-jang --temp 1.0 --top-p 0.95
```

NVIDIA's settings are temperature 1.0 and top-p 0.95. The model thinks before
it answers; pass `enable_thinking: false` in `chat_template_kwargs` to turn that
off.

## How it was made

GPTQ with bits per component ("JANG"), group size 64:

| Component | Bits |
|---|---|
| attention, shared experts, output head | 8 |
| Mamba layers, embeddings | 6 |
| routed experts, up / down | 5 / 5 |

Output head and embeddings use plain rounding. Calibration: 64 × 512 tokens,
half wikitext-2 train, half Python code. Pipeline:
[quant-ternary](https://github.com/rromenskyi/quant-ternary/tree/main/nemotron-extreme-quant).
For GGUF, see the
[community builds](https://huggingface.co/models?other=base_model:quantized:nvidia/Nemotron-Labs-Cascade-3-30B-A3B).

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms.

## License

**OpenMDW License Agreement, version 1.1**, the same license as the base model;
see [`LICENSE`](LICENSE).

Modified from [nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B):
weights quantized and converted to MLX as described above.
