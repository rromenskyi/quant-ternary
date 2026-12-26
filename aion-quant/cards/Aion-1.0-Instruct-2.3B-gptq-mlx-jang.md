---
license: mit
license_link: LICENSE
base_model: microsoft/Aion-1.0-Instruct-2.3B
pipeline_tag: text-generation
library_name: mlx
language: [en, de, es, pt, it, fr, zh, ja]
tags:
  - mlx
  - quantized
  - aion
  - tool-use
  - gptq
  - jang
---

# Aion 1.0 Instruct 2.3B — MLX, GPTQ JANG, 2.1 GB

Microsoft's [Aion 1.0 Instruct](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B)
is a small model for on-device work: summaries, rewriting, chat, tool calls.
Eight languages, 32K tokens of context, text only. This build is less than half the size of BF16 (4.6 GB) with no measurable perplexity loss.

> **Needs our mlx-lm fork.** Released mlx-lm can't load Aion yet; our fork can
> ([ipsupport-llc/mlx-lm](https://github.com/ipsupport-llc/mlx-lm), `main`).

## Measured

Against the BF16 model in the same MLX code, 20 × 512 tokens each of wikitext-2
test, Python standard library code, and WMT24++ in German, Spanish, Portuguese,
Italian, French, Chinese and Japanese:

| Text | PPL, BF16 | PPL, this build | KL | Same top token |
|---|---|---|---|---|
| wikitext | 8.310 | 8.308 (0.0 %) | 0.0024 | 97.4 % |
| code | 5.528 | 5.518 (-0.2 %) | 0.0018 | 98.1 % |
| seven languages | 15.025 | 15.019 (0.0 %) | 0.0021 | 97.3 % |

Smaller, 1.5 GB, about +1 % perplexity: [Aion-1.0-Instruct-2.3B-gptq-mlx-jang-small](https://huggingface.co/roman220220/Aion-1.0-Instruct-2.3B-gptq-mlx-jang-small). GGUF: [Aion-1.0-Instruct-2.3B-GGUF-jang-imatrix](https://huggingface.co/roman220220/Aion-1.0-Instruct-2.3B-GGUF-jang-imatrix).

The MLX port was checked against Microsoft's Transformers code on the BF16
weights, 4096 tokens in fp32: KL 3e-7, also past the sliding window and through
the cache.

The build answered seven prompts correctly at temperature 0: arithmetic, German,
Spanish, Japanese, a small function, a summary and a tool call. That is a smoke
test, not a benchmark; Microsoft's scores are for BF16. Speed on a Mac is not
measured yet.

## Usage

```bash
pip install "git+https://github.com/ipsupport-llc/mlx-lm.git@main"
mlx_lm.server --model roman220220/Aion-1.0-Instruct-2.3B-gptq-mlx-jang
```

Tool calls work through the server's OpenAI-compatible API.

## How it was made

GPTQ at 8 bits for attention and 6 for the MLP, group size 64. The embedding,
which is also the output matrix, is 8-bit with plain rounding. Scales and biases are
rounded to BF16, as MLX stores them, before the codes are chosen, so GPTQ
corrects for that rounding too. Calibration: 384 × 512 tokens, a quarter
wikitext-2, a quarter Python code, half human-written prompts and answers in the
model's eight languages ([Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset)).
Pipeline: [quant-ternary](https://github.com/rromenskyi/quant-ternary/tree/main/aion-quant).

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

**MIT**, the same license as the base model; see [`LICENSE`](LICENSE).

Modified from [microsoft/Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B):
weights quantized and converted to MLX as described above.
