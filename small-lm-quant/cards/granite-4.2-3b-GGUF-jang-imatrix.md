---
license: apache-2.0
license_link: LICENSE
base_model: ibm-granite/granite-4.2-3b
pipeline_tag: text-generation
language: [en, de, es, fr, ja, pt, ar, cs, it, ko, nl, zh]
tags:
  - gguf
  - llama.cpp
  - granite
  - granite-4.2
  - tool-use
  - jang
  - imatrix
  - quantized
---

# Granite 4.2 3B — GGUF, JANG + imatrix

IBM's [Granite 4.2 3B](https://huggingface.co/ibm-granite/granite-4.2-3b) is a small text model with
optional thinking and tool calls, 12 tested languages, 128K tokens of context.

| File | Size | PPL change, text / code / languages | KL, text / code / languages |
|---|---|---|---|
| `Q8_0` | 3.89 GB | +0.7 % / +0.3 % / +0.7 % | 0.006 / 0.008 / 0.003 |
| `Q6_K-jang` | 3.28 GB | +0.7 % / +0.3 % / +0.3 % | 0.011 / 0.010 / 0.006 |
| `Q5_K-jang` | 2.95 GB | +1.1 % / +0.3 % / +1.0 % | 0.019 / 0.023 / 0.015 |
| `Q4_K-jang` | 2.74 GB | +2.9 % / +0.4 % / +2.2 % | 0.041 / 0.030 / 0.035 |
| `Q4_K-small` | 2.21 GB | +3.8 % / +1.4 % / +3.5 % | 0.063 / 0.049 / 0.052 |

Against the BF16 GGUF (7.32 GB), `llama-perplexity --kl-divergence`, 20 × 1024
tokens each of wikitext-2 test, Python standard library code, and WMT24++ in
Russian, Chinese, German, Spanish, French and Japanese.

**Which one:** `Q5_K-jang` is a good default. `Q4_K-small` fits a 3 GB budget with 8K of context, or
about 4 GB with 32K.

## Memory

Buffers llama-server allocates with every layer on the GPU and an 8-bit KV cache:

| File | Context | GPU | GPU and CPU together |
|---|---|---|---|
| `Q4_K-small` | 8K | 2.49 GB | 2.67 GB |
| `Q4_K-small` | 32K | 3.60 GB | 3.81 GB |

The GPU driver needs some memory on top.

## Tried

`Q4_K-small` got the same 18 prompts as the BF16 model, thinking on, one run each: code, arithmetic,
SQL, JSON, a summary, five facts, a log to diagnose and tool calls. It answered all of them
usefully. Thinking can be long: a small logic puzzle took 5,800 tokens, most of an 8K context.

**Languages:** Russian isn't on IBM's list, but the answers in it were readable and mostly correct.

This is a quick check, not a benchmark; the authors' scores are for the original weights.

## Usage

Checked with llama.cpp b13642.

```bash
llama-server -m granite-4.2-3b-Q5_K-jang.gguf -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 --jinja --temp 1.0 --top-p 0.95
```

`--jinja` turns on the model's own chat template, which tool calls need. To turn thinking off,
send `"chat_template_kwargs": {"enable_thinking": false}` with the request.

## How it was made

The `jang` files keep attention, the embedding and the output matrix at Q8_0, and
lower only the MLP; in `Q4_K-jang` the MLP's `ffn_down` stays at Q5_K. `Q4_K-small` has the embedding at
Q4_K, the output matrix at Q6_K and attention at Q5_K. The importance matrix is included
(`imatrix-granite-4.2-3b.gguf`) for your own builds.

It was computed on the BF16 model over text: a quarter wikitext-2, a quarter Python code, half
human-written prompts and answers ([Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset))
in English, Russian, Chinese, Japanese and five European languages, in the model's chat format. Pipeline:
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
weights converted to GGUF and quantized as described above.
