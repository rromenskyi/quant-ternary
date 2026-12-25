---
license: mit
license_link: LICENSE
base_model: microsoft/Aion-1.0-Instruct-2.3B
pipeline_tag: text-generation
language: [en, de, es, pt, it, fr, zh, ja]
tags:
  - gguf
  - llama.cpp
  - aion
  - tool-use
  - jang
  - imatrix
  - quantized
---

# Aion 1.0 Instruct 2.3B — GGUF, JANG + imatrix

Microsoft's [Aion 1.0 Instruct](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B)
is a small model for on-device work: summaries, rewriting, chat, tool calls. A
later version of it is due to ship with Windows. Eight languages, 32K tokens of
context, text only.

| File | Size | PPL change, text / code / languages | KL, text / code / languages |
|---|---|---|---|
| `Q8_0` | 2.44 GB | 0.0 % / +0.2 % / +0.1 % | 0.0019 / 0.0015 / 0.0019 |
| `Q6_K-jang` | 2.10 GB | -0.2 % / -0.7 % / -0.2 % | 0.0033 / 0.0033 / 0.0036 |
| `Q5_K-jang` | 1.91 GB | +0.1 % / +0.3 % / +0.3 % | 0.0041 / 0.0031 / 0.0040 |
| `Q4_K-jang` | 1.79 GB | +0.4 % / +0.4 % / +0.8 % | 0.0087 / 0.0060 / 0.0085 |
| `Q4_K-small` | 1.46 GB | +1.2 % / +0.5 % / +1.1 % | 0.0130 / 0.0094 / 0.0127 |

Against the BF16 GGUF (4.59 GB), `llama-perplexity --kl-divergence`, 20 × 1024
tokens each of wikitext-2 test, Python standard library code, and WMT24++ news and
speech in German, Spanish, Portuguese, Italian, French, Chinese and Japanese.

**Which one:** `Q5_K-jang` is a good default; `Q4_K-small` where memory is tight.

The `jang` files keep attention and the embedding, which is also the output
matrix, at Q8_0, and lower only the MLP. `Q4_K-small` has the embedding at Q6_K
and attention at Q5_K. The importance matrix is included
(`imatrix-Aion-1.0-Instruct-2.3B.gguf`) for your own builds.

For Macs there are MLX builds: [2.1 GB](https://huggingface.co/roman220220/Aion-1.0-Instruct-2.3B-gptq-mlx-jang) and [1.5 GB](https://huggingface.co/roman220220/Aion-1.0-Instruct-2.3B-gptq-mlx-jang-small).

Each file answered seven prompts correctly at temperature 0: arithmetic, German,
Spanish, Japanese, a small function, a summary and a tool call. That is a smoke
test, not a benchmark; Microsoft's scores are for BF16.

## Usage

Needs llama.cpp from 17 December 2026 or later (checked with b13642).

```bash
llama-server -m Aion-1.0-Instruct-2.3B-Q5_K-jang.gguf -ngl 99 -c 32768 -fa on --jinja
```

`--jinja` turns on the model's own chat template, which tool calls need. The
template puts the current date into the system prompt.

The importance matrix was computed on the BF16 model over text: a quarter
wikitext-2, a quarter Python code, half human-written prompts and answers in the
model's eight languages ([Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset)),
in its chat format. Pipeline:
[quant-ternary](https://github.com/rromenskyi/quant-ternary/tree/main/aion-quant).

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
weights converted to GGUF and quantized as described above.
