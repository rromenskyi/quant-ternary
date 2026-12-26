---
license: apache-2.0
license_link: LICENSE
base_model: Nanbeige/Nanbeige4.3-3B
pipeline_tag: text-generation
language: [en, zh]
tags:
  - gguf
  - llama.cpp
  - nanbeige
  - looped-transformer
  - agent
  - tool-use
  - jang
  - imatrix
  - quantized
---

# Nanbeige4.3 3B — GGUF, JANG + imatrix

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is a small agentic text model with
optional thinking and tool calls. It runs its 22 layers twice per token.

**Read the KL column, not perplexity.** This model's perplexity moves by 1–2 % from
numerics alone: BF16 against itself, with flash attention off, gives +1.8 % / +0.8 % / +2.0 %
at KL 0.003 / 0.008 / 0.003. The KL of the files below is well above that, so the difference is real.
It is also larger than for most models at the same bits, probably because every layer's error counts twice.

**The cache is large for a 3B model**, because each of the two passes keeps its own.

| File | Size | PPL change, text / code / languages | KL, text / code / languages |
|---|---|---|---|
| `Q8_0` | 4.43 GB | +2.0 % / +0.6 % / -1.8 % | 0.025 / 0.038 / 0.069 |
| `Q6_K-jang` | 3.91 GB | +3.6 % / +1.3 % / -2.0 % | 0.031 / 0.057 / 0.088 |
| `Q5_K-jang` | 3.62 GB | +1.9 % / +0.2 % / -1.4 % | 0.048 / 0.080 / 0.079 |
| `Q4_K-jang` | 3.44 GB | +1.5 % / -2.9 % / -2.2 % | 0.078 / 0.125 / 0.182 |

Against the BF16 GGUF (8.34 GB), `llama-perplexity --kl-divergence`, 20 × 1024
tokens each of wikitext-2 test, Python standard library code, and WMT24++ in
Russian, Chinese, German, Spanish, French and Japanese.

**Which one:** `Q5_K-jang`. `Q4_K-jang` saves only 0.18 GB, and its KL is 1.6 to 2.3 times higher.

## Memory

Buffers llama-server allocates with every layer on the GPU and an 8-bit KV cache:

| File | Context | GPU | GPU and CPU together |
|---|---|---|---|
| `Q5_K-jang` | 32K | 6.43 GB | 7.04 GB |
| `Q4_K-jang` | 32K | 6.25 GB | 6.86 GB |
| `Q4_K-jang` | 8K | 3.78 GB | 4.36 GB |

The GPU driver needs some memory on top.

## Tried

`Q5_K-jang` and `Q4_K-jang` each got the same 18 prompts as the BF16 model, thinking on, one run each:
code, arithmetic, SQL, JSON, a summary, five facts, a log to diagnose and tool calls. `Q5_K-jang`
answered all of them usefully; `Q4_K-jang` got one logic puzzle wrong. Thinking can be long: up to 5,900 tokens.

This is a quick check, not a benchmark; the authors' scores are for the original weights.

## Usage

Checked with llama.cpp b13642.

```bash
llama-server -m Nanbeige4.3-3B-Q5_K-jang.gguf -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 --jinja --temp 0.6 --top-p 0.95
```

`--jinja` turns on the model's own chat template, which tool calls need. To turn thinking off,
send `"chat_template_kwargs": {"enable_thinking": false}` with the request.

## How it was made

The `jang` files keep attention, the embedding and the output matrix at Q8_0, and
lower only the MLP; in `Q4_K-jang` the MLP's `ffn_down` stays at Q5_K. The importance matrix is included
(`imatrix-Nanbeige4.3-3B.gguf`) for your own builds.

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

Modified from [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B):
weights converted to GGUF and quantized as described above.
