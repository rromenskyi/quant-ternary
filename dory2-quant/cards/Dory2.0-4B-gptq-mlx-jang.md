---
license: other
license_name: openmdw-1.1
license_link: LICENSE
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
pipeline_tag: text-generation
library_name: mlx
language:
  - en
tags:
  - mlx
  - quantized
  - dory2
  - nemotron
  - gptq
  - jang
---

# Nemotron-Labs Dory 2.0 4B — MLX, GPTQ JANG, 4.1 GB

NVIDIA's [Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
is a looped model: a shared block of 24 layers runs one to four times per
token. More loops give better answers and shorter reasoning, from the same
weights. This build is half the size of BF16 (8.2 GB) with no measurable perplexity loss.

> **Needs our mlx-lm fork.** Released mlx-lm and LLMTray can't load Dory 2.0
> yet. The model code is in
> [ipsupport-llc/mlx-lm#79](https://github.com/ipsupport-llc/mlx-lm/pull/79);
> LLMTray gets it with a later update of its runtime.

## Measured

Against the BF16 model in the same MLX code, 20 × 512 tokens each of
wikitext-2 test and Python standard library code:

| Loops | Text | PPL, BF16 | PPL, this build | KL | Same top token |
|---|---|---|---|---|---|
| 4 | wikitext | 8.528 | 8.528 (0.0 %) | 0.0027 | 96.9 % |
| 4 | code | 4.615 | 4.612 (-0.1 %) | 0.0028 | 98.1 % |
| 2 | wikitext | 8.818 | 8.817 (0.0 %) | 0.0028 | 96.8 % |
| 2 | code | 4.727 | 4.720 (-0.2 %) | 0.0028 | 98.3 % |

Smaller, 3.4 GB, +0.6 to +1.1 % perplexity: [Dory2.0-4B-gptq-mlx-jang-small](https://huggingface.co/roman220220/Dory2.0-4B-gptq-mlx-jang-small). GGUF: [Dory2.0-4B-GGUF-jang-imatrix](https://huggingface.co/roman220220/Dory2.0-4B-GGUF-jang-imatrix).

The MLX port itself was checked against NVIDIA's llama.cpp branch on the BF16
weights: KL 0.00003–0.00005 in fp32 on the same tokens.

Loaded from this repo at 2 loops, the model solved a small arithmetic prompt
and made a correct tool call. That is a smoke test, not a benchmark; NVIDIA's
scores are for BF16. Speed on a Mac is not measured yet.

## Usage

```bash
pip install "git+https://github.com/ipsupport-llc/mlx-lm.git@refs/pull/79/head"
mlx_lm.server --model roman220220/Dory2.0-4B-gptq-mlx-jang --recurrent-loops 2 --temp 1.0 --top-p 0.95
```

`--recurrent-loops` takes 1 to 4 (the model's default is 4); a request can also
set `recurrent_loops`. NVIDIA suggests starting with 2, and 4 for agentic work.
`--recurrent-kv-cache last_loop` keeps one attention cache for all loops
instead of one per loop. The model reasons at length before it answers, often
one to three thousand tokens on simple questions, so leave room in the token
limit, and keep the temperature at 1.0.

## How it was made

GPTQ at 8 bits for attention and delta layers and 6 for the MLP, group size 64; embeddings and output head 8-bit, plain
rounding. The loop conditioning, the state update and the delta rule's gates
stay in BF16.

- The shared block has one set of weights for all loops, so its GPTQ statistics
  add up the inputs of every loop, from runs with 4 loops and with 2.
- Scales and biases are rounded to BF16, as MLX stores them, before the codes
  are chosen, so GPTQ corrects for that rounding too.
- Calibration: 128 × 512 tokens, half wikitext-2 train, half Python code.

## The IPSupport local-AI stack

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — local AI for macOS and
  Windows: chat with local models, serve an OpenAI-compatible API.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — an AI
  coding agent for real repositories: analyze, fix, test, report.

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

Modified from [nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16):
weights quantized and converted to MLX as described above.
