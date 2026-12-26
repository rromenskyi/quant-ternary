---
license: apache-2.0
license_link: LICENSE
base_model: ibm-granite/granite-4.2-3b
pipeline_tag: text-generation
library_name: mlx
language: [en, de, es, fr, ja, pt, ar, cs, it, ko, nl, zh]
tags:
  - mlx
  - quantized
  - granite
  - granite-4.2
  - tool-use
  - gptq
  - jang
---

# Granite 4.2 3B — MLX, GPTQ JANG, 2.6 GB

IBM's [Granite 4.2 3B](https://huggingface.co/ibm-granite/granite-4.2-3b) is a small text model with
optional thinking and tool calls, 12 tested languages, 128K tokens of context.
The BF16 weights are 7.3 GB.

## Measured

Against the BF16 model in the same MLX code, 20 × 512 tokens each of wikitext-2
test, Python standard library code, and WMT24++ in Russian, Chinese, German,
Spanish, French and Japanese:

| Text | PPL, BF16 | PPL, this build | KL | Same top token |
|---|---|---|---|---|
| wikitext | 13.442 | 13.756 (+2.3 %) | 0.0331 | 92.3 % |
| code | 3.919 | 3.911 (-0.2 %) | 0.0149 | 96.3 % |
| six languages | 10.331 | 10.485 (+1.5 %) | 0.0203 | 93.3 % |

Larger, closer to the original, 3.3 GB: [granite-4.2-3b-gptq-mlx-jang](https://huggingface.co/roman220220/granite-4.2-3b-gptq-mlx-jang). GGUF: [granite-4.2-3b-GGUF-jang-imatrix](https://huggingface.co/roman220220/granite-4.2-3b-GGUF-jang-imatrix).

mlx-lm was checked against the Transformers code on the BF16 weights, 4096 tokens in
fp32: mean KL 6e-5, nearly all of it from one token.

The build answered the same 18 prompts as the BF16 model, thinking on, one run each: code,
arithmetic, SQL, JSON, a summary, five facts, a log to diagnose and tool calls. One small logic puzzle came out
wrong, and on one prompt it was still thinking at 12,000 tokens.

**Thinking can be very long, in BF16 too.** Asked eight times to find a one-line bug, with a limit of 8,000
tokens, BF16 took 769 to 7,853 tokens, the 8/6-bit build ran into the limit twice and the 6/5-bit build
never; every finished answer was right. Set a token limit.

This is a quick check, not a benchmark. Speed on a Mac is not measured yet.

## Usage

Works with released mlx-lm (checked with 0.32.2, tool calls included).

```bash
pip install -U mlx-lm
mlx_lm.server --model roman220220/granite-4.2-3b-gptq-mlx-jang-small --temp 1.0 --top-p 0.95 --top-k 40 --min-p 0.05
```

`--top-k` and `--min-p` are llama.cpp's defaults, which mlx-lm leaves off. Without them stray
words and symbols can slip in, mostly in languages the model is weak in. To turn thinking off, send `"chat_template_kwargs": {"enable_thinking": false}` with the request.

## How it was made

GPTQ at 6 bits for attention and 5 for the MLP, group size 64. The embedding is 4-bit
and the output matrix 6-bit, both with plain rounding. Scales and biases are rounded to BF16, as
MLX stores them, before the codes are chosen, so GPTQ corrects for that rounding too.
Plain rounding at 6 bits for attention and 4 for the MLP is far worse on this model: KL 0.17 / 0.07 / 0.13.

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

Modified from [ibm-granite/granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b):
weights quantized and converted to MLX as described above.
