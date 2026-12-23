---
license: other
license_name: openmdw-1.1
license_link: LICENSE
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
pipeline_tag: text-generation
language:
  - en
tags:
  - gguf
  - llama.cpp
  - dory2
  - nemotron
  - jang
  - imatrix
  - quantized
---

# Nemotron-Labs Dory 2.0 4B — quantized GGUFs (imatrix)

NVIDIA's [Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
is a looped model: a shared block of 24 layers runs one to four times per
token. More loops give better answers and shorter reasoning, from the same
weights. NVIDIA ships the GGUF in BF16 only (8.2 GB); these are smaller builds
of it.

> **Needs NVIDIA's llama.cpp branch for now.** Dory 2.0 is not in llama.cpp
> releases yet ([PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766)).
> Stock llama.cpp, ollama and LLMTray for Windows can't load these files until
> it is merged. Build
> [shan18/llama.cpp, branch `nemotron-academia`](https://github.com/shan18/llama.cpp/tree/nemotron-academia)
> at `c7a2009584dce855eb7dece379010e89f1ceb521`, the revision NVIDIA's card pins
> and the one used here.

| File | Size | Attention, delta layers | MLP |
|---|---|---|---|
| `Dory2.0-4B-Q8_0.gguf` | 4.57 GB | Q8_0 | Q8_0 |
| `Dory2.0-4B-Q6_K-jang.gguf` | 4.15 GB | Q8_0 | Q6_K |
| `Dory2.0-4B-Q4_K-jang.gguf` | 3.81 GB | Q8_0 | up Q4_K, down Q5_K |
| `Dory2.0-4B-Q4_K-small.gguf` | 3.18 GB | Q5_K | Q4_K |
| `imatrix-Dory2.0-4B.gguf` | 8 MB | the importance matrix, for your own builds | |

In every file the embeddings and output are Q8_0. The loop conditioning, the
state update and the delta rule's gates stay in BF16: they are small, and every
loop goes through them.

For Macs there is an MLX build:
[Dory2.0-4B-gptq-mlx-jang](https://huggingface.co/roman220220/Dory2.0-4B-gptq-mlx-jang).

**Which one:** `Q6_K-jang` is as good as Q8_0 in these measurements;
`Q4_K-small` is the one for tight memory.

## Measured

Against NVIDIA's BF16 GGUF, `llama-perplexity --kl-divergence`, 20 × 1024
tokens each of wikitext-2 test and Python standard library code:

| File | Loops | PPL change, text / code | KL, text / code | Same top token, text / code |
|---|---|---|---|---|
| Q8_0 | 4 | +0.4 % / +0.1 % | 0.0012 / 0.0007 | 98.3 % / 99.1 % |
| Q8_0 | 2 | +0.3 % / +0.1 % | 0.0011 / 0.0007 | 98.3 % / 99.0 % |
| Q6_K-jang | 4 | +0.3 % / +0.0 % | 0.0020 / 0.0013 | 97.7 % / 98.8 % |
| Q6_K-jang | 2 | +0.3 % / -0.0 % | 0.0021 / 0.0012 | 97.5 % / 98.9 % |
| Q4_K-jang | 4 | +0.6 % / +0.3 % | 0.0118 / 0.0061 | 94.9 % / 97.4 % |
| Q4_K-jang | 2 | +0.4 % / +0.2 % | 0.0111 / 0.0060 | 95.1 % / 97.3 % |
| Q4_K-small | 4 | +0.9 % / +0.6 % | 0.0207 / 0.0106 | 93.2 % / 96.8 % |
| Q4_K-small | 2 | +0.8 % / +0.6 % | 0.0209 / 0.0107 | 93.4 % / 96.7 % |

All four files made a correct tool call at 2 and at 4 loops. No benchmarks were
run on the quantized files; NVIDIA's scores are for BF16.

Speed on an NVIDIA DGX Spark, one request, tokens per second:

| | Q8_0 | Q6_K-jang | Q4_K-jang | Q4_K-small |
|---|---|---|---|---|
| 2 loops | 35 | 36 | 39 | 45 |
| 4 loops | 22 | 23 | 25 | 30 |

## Usage

```bash
llama-server -m Dory2.0-4B-Q6_K-jang.gguf -ngl 99 -c 32768 -fa on --jinja \
  --override-kv dory2.num_loops=int:2 --temp 1.0 --top-p 0.95
```

`dory2.num_loops` sets the loop count, 1 to 4 (the file's default is 4). NVIDIA
suggests starting with 2, and 4 for agentic work. The model reasons at length
before it answers, often one to three thousand tokens on simple questions, so
leave room in the token limit. Keep the temperature at 1.0: with greedy
decoding `Q4_K-jang` once kept repeating its final answer until the limit (one
of four test prompts). With these settings it, `Q6_K-jang` and `Q4_K-small`
answered all four correctly, as BF16 did.

## How they were made

`llama-quantize` on NVIDIA's BF16 GGUF with an importance matrix over 262 × 512
tokens of general text and Python code in alternating 4 KB pieces, at four
loops. The shared block's statistics add up over all its loops.

`llama-imatrix` in that branch crashes on this model: it reads the name of an
operation's first input, and the loop embedding starts with an operation that
has none. The fix is
[three lines](imatrix-null-src.patch),
only needed to compute an importance matrix, not to run the files.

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

Modified from [nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF):
weights re-quantized as described above.
