---
license: apache-2.0
license_link: LICENSE
base_model: openbmb/MiniCPM5-2B
pipeline_tag: text-generation
language: [en, zh]
tags:
  - gguf
  - llama.cpp
  - minicpm5
  - tool-use
  - jang
  - imatrix
  - quantized
---

# MiniCPM5 2B — GGUF, JANG + imatrix

OpenBMB's [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) is a small text model with
optional thinking and tool calls, 128K tokens of context.

| File | Size | PPL change, text / code / languages | KL, text / code / languages |
|---|---|---|---|
| `Q8_0` | 2.68 GB | +0.1 % / 0.0 % / +0.3 % | 0.002 / 0.002 / 0.002 |
| `Q6_K-jang` | 2.30 GB | +0.2 % / +0.8 % / +0.4 % | 0.004 / 0.006 / 0.004 |
| `Q5_K-jang` | 2.09 GB | +1.3 % / +1.0 % / +1.2 % | 0.011 / 0.019 / 0.013 |
| `Q4_K-jang` | 1.95 GB | +1.8 % / +3.1 % / +3.3 % | 0.029 / 0.052 / 0.036 |
| `Q4_K-small` | 1.54 GB | +2.4 % / +4.3 % / +5.9 % | 0.046 / 0.082 / 0.061 |

Against the BF16 GGUF (5.04 GB), `llama-perplexity --kl-divergence`, 20 × 1024
tokens each of wikitext-2 test, Python standard library code, and WMT24++ in
Russian, Chinese, German, Spanish, French and Japanese.

**Which one:** `Q5_K-jang`. It fits a 3 GB budget with the full 32K context and is clearly closer
to the original than the 4-bit files.

## Memory

Buffers llama-server allocates with every layer on the GPU and an 8-bit KV cache:

| File | Context | GPU | GPU and CPU together |
|---|---|---|---|
| `Q5_K-jang` | 32K | 2.63 GB | 2.97 GB |
| `Q4_K-jang` | 32K | 2.50 GB | 2.84 GB |

The GPU driver needs some memory on top.

## Tried

`Q5_K-jang`, `Q4_K-jang` and `Q4_K-small` each got the same 18 prompts as the BF16 model, thinking
on, one run each. In English, code, arithmetic, JSON, a summary, five facts and the tool calls came out right. Weak
spots: rewriting a message politely, and SQL details (`Q5_K-jang` cut off the last day of the
year, `Q4_K-small` wrote SQLite syntax when asked for PostgreSQL).

**Languages:** English and Chinese are the model's own. Russian is poor already in BF16, and the
quantized files sometimes drop Chinese or English words into it. With thinking off the model
is much weaker; leave it on.

This is a quick check, not a benchmark; the authors' scores are for the original weights.

## Usage

Checked with llama.cpp b13642.

```bash
llama-server -m MiniCPM5-2B-Q5_K-jang.gguf -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 --jinja --temp 1.0 --top-p 0.95
```

`--jinja` turns on the model's own chat template, which tool calls need. To turn thinking off,
send `"chat_template_kwargs": {"enable_thinking": false}` with the request.

## How it was made

The `jang` files keep attention, the embedding and the output matrix at Q8_0, and
lower only the MLP; in `Q4_K-jang` the MLP's `ffn_down` stays at Q5_K. `Q4_K-small` has the embedding at
Q4_K, the output matrix at Q6_K and attention at Q5_K. The importance matrix is included
(`imatrix-MiniCPM5-2B.gguf`) for your own builds.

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

Modified from [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B):
weights converted to GGUF and quantized as described above.
