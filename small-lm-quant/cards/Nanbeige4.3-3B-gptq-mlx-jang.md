---
license: apache-2.0
license_link: LICENSE
base_model: Nanbeige/Nanbeige4.3-3B
pipeline_tag: text-generation
library_name: mlx
language: [en, zh]
tags:
  - mlx
  - quantized
  - nanbeige
  - looped-transformer
  - agent
  - tool-use
  - gptq
  - jang
---

# Nanbeige4.3 3B — MLX, GPTQ JANG, 3.9 GB

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is a small agentic text model with
optional thinking and tool calls. It runs its 22 layers twice per token.
The BF16 weights are 8.3 GB.

## Measured

Against the BF16 model in the same MLX code, 20 × 512 tokens each of wikitext-2
test, Python standard library code, and WMT24++ in Russian, Chinese, German,
Spanish, French and Japanese:

| Text | PPL, BF16 | PPL, this build | KL | Same top token |
|---|---|---|---|---|
| wikitext | 37.638 | 37.704 (+0.2 %) | 0.0238 | 93.6 % |
| code | 5.394 | 5.428 (+0.6 %) | 0.0131 | 96.8 % |
| six languages | 61.683 | 61.724 (+0.1 %) | 0.0145 | 94.5 % |

Compare the KL rather than perplexity: this model's perplexity moves by 1–2 % from numerics alone.

GGUF: [Nanbeige4.3-3B-GGUF-jang-imatrix](https://huggingface.co/roman220220/Nanbeige4.3-3B-GGUF-jang-imatrix).

mlx-lm was checked against the Transformers code on the BF16 weights, 4096 tokens in
fp32: KL 3e-5.

The build answered the same 18 prompts as the BF16 model, thinking on, one run each: code,
arithmetic, SQL, JSON, a summary, five facts, a log to diagnose and tool calls.
Thinking can be long: thousands of tokens on some prompts. This is a quick check, not a benchmark. Speed on a Mac is not measured yet.

## Usage

Works with released mlx-lm (checked with 0.32.2, tool calls included).

```bash
pip install -U mlx-lm
mlx_lm.server --model roman220220/Nanbeige4.3-3B-gptq-mlx-jang --temp 0.6 --top-p 0.95 --top-k 40 --min-p 0.05
```

`--top-k` and `--min-p` are llama.cpp's defaults, which mlx-lm leaves off. Without them stray
words and symbols can slip in, mostly in languages the model is weak in. To turn thinking off, send `"chat_template_kwargs": {"enable_thinking": false}` with the request.

## How it was made

GPTQ at 8 bits for attention and 6 for the MLP, group size 64. The embedding is 8-bit
and the output matrix 8-bit, both with plain rounding. Scales and biases are rounded to BF16, as
MLX stores them, before the codes are chosen, so GPTQ corrects for that rounding too.
Plain rounding at 6 bits for attention and 4 for the MLP is far worse on this model: KL 0.25 / 0.14 / 0.52.

Calibration: 384 × 512 tokens, a quarter wikitext-2, a quarter Python code, half human-written
prompts and answers ([Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset)) in English,
Russian, Chinese, Japanese and five European languages, in the model's chat format. Pipeline:
[quant-ternary](https://github.com/rromenskyi/quant-ternary).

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

**Apache 2.0**, the same license as the base model; see [`LICENSE`](LICENSE).

Modified from [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B):
weights quantized and converted to MLX as described above.
