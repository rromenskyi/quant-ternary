---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
pipeline_tag: image-text-to-text
tags:
  - gguf
  - llama.cpp
  - qwen4_moe
  - moe
  - vision
  - mtp
  - jang
  - imatrix
  - quantized
---

<p align="center">
  <img src="llmtray-banner.png" alt="LLMTray" width="100%">
</p>

# Qwen4-35B-A3B — GGUF, imatrix + JANG-mixed (text, vision, MTP)

> ### ▶ Run it locally in [LLMTray for Windows](https://github.com/ipsupport-llc/llmtray-windows)
> **LLMTray — Local AI Runtime for Windows.** Run local models. Serve an
> OpenAI-compatible API. Connect your coding agents and apps. Free, built on
> llama.cpp, runs GGUF models like this one (x64 and ARM64); nothing leaves your PC.
> Qwen4 needs llama.cpp b13016 or later: it runs in LLMTray for Windows from the
> release that ships that runtime. On a Mac, use the MLX sibling
> [roman220220/Qwen4-35B-A3B-gptq-mlx-jang](https://huggingface.co/roman220220/Qwen4-35B-A3B-gptq-mlx-jang)
> in [LLMTray for macOS](https://www.ipsupport.us/llmtray/). Also works with llama.cpp
> (see Usage); the files include a vision mmproj and the MTP head.
>
> [![Get LLMTray from the Microsoft Store](https://img.shields.io/badge/Microsoft_Store-Get_LLMTray-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://apps.microsoft.com/detail/9NPT1456KS29)
> [![Download LLMTray for Windows](https://img.shields.io/badge/Download-LLMTray%20for%20Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/ipsupport-llc/llmtray-windows/releases/latest/download/LLMTray-x64-setup.exe)
> [![Download LLMTray for Mac](https://img.shields.io/badge/Download-LLMTray%20for%20Mac-2f7d4f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ipsupport-llc/llmtray/releases/latest/download/LLMTray-Full.dmg)

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) — Qwen's 35 B
mixture-of-experts model (256 routed experts, 8 active, about 3 B parameters per
token), with hybrid linear / sparse attention, hyper-connections, a per-layer
n-gram embedding, a vision encoder and an MTP layer — quantized to GGUF with an
importance matrix computed on general text plus Python code and a per-component
type recipe. Two text builds:

| File | Size | Routed experts | For |
|---|---|---|---|
| `Qwen4-35B-A3B-jang.gguf` | 34.3 GB | gate / up `Q4_K`, down `Q5_K` | 48 GB+ machines |
| `Qwen4-35B-A3B-small.gguf` | 30.1 GB | gate / up `IQ3_S`, down `Q4_K` | 32–48 GB machines |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf` | 0.61 GB | vision encoder | images |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2.0 GB | MTP layer | speculative decoding |
| `imatrix-Qwen4-35B-A3B.gguf` | 0.39 GB | the importance matrix | your own quants |

11.5 GB of each text file is the n-gram embedding table (`per_layer_token_embd`,
41 GB in bf16, here `IQ4_NL`). llama.cpp reads it lazily from disk, so it costs
disk space, not memory: resident memory is about 23 GB (jang) or 19 GB (small).

## The recipe

| Component | Tensors | Type |
|---|---|---|
| Routed experts, gate / up (256 × 40 layers) | `ffn_gate_exps`, `ffn_up_exps` | `Q4_K` (jang) / `IQ3_S` (small) |
| Routed experts, down | `ffn_down_exps` | `Q5_K` (jang) / `Q4_K` (small) |
| Full attention (10 of 40 layers) and the linear-attention input projection (30 layers) | `attn_q/k/v/output`, `attn_qkv_gate` | `Q8_0` |
| Linear-attention output | `ssm_out` | `Q6_K` |
| Shared expert | `ffn_*_shexp` | `Q6_K` |
| Embeddings, output head, per-layer embedding projections | `token_embd`, `output`, `ple_key/value` | `Q8_0` |
| N-gram embedding table | `per_layer_token_embd` | `IQ4_NL` |
| Hyper-connection mixers, delta-rule gates, PLE conv, QSA indexer | `hc_*`, `ssm_beta_alpha`, `ple_conv1d`, `indexer.*` | `BF16` |
| Router, norms | — | `F32` |

Importance matrix: `llama-imatrix` over 400 chunks of 512 tokens of bartowski's
`calibration_datav3` plus Python library sources (not the standard library, which
is the code test set below), computed on a `Q8_0` of the model.

## Measurements

Perplexity with `llama-perplexity`, 40 × 512-token chunks, on English text
(wikitext-2 test) and Python code (the Python standard library), against a
`Q8_0` of the same model (the 111 GB bf16 GGUF didn't fit the test machine's
memory):

| | Size | PPL text | vs Q8_0 | PPL code | vs Q8_0 |
|---|---|---|---|---|---|
| `Q8_0` | 59.1 GB | 6.446 | — | 2.367 | — |
| **jang** | **34.3 GB** | **6.439** | **±0 %** | **2.425** | **+2.5 %** |
| **small** | **30.1 GB** | **6.693** | **+3.8 %** | **2.481** | **+4.8 %** |

Decoding speed on an NVIDIA DGX Spark (GB10), llama.cpp built for `sm_121`, with
the MTP head drafting: **77 tokens/s** (jang) and **79 tokens/s** (small); about
63 % of the drafted tokens were accepted. The prebuilt CUDA image of llama.cpp ran
the same model at 14 tokens/s on that machine: build for your GPU.

These are language-modelling numbers. The benchmarks on the base model's card are
Qwen's, for the bf16 model; they weren't re-run on these quantizations.

## Usage

Needs llama.cpp with `qwen4_moe` support (b13016 or later). Launch with `--jinja`
so the model's chat template applies.

```bash
llama-server -m Qwen4-35B-A3B-jang.gguf \
  --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf \
  -ngl 999 -ngld 999 -fa on -c 131072 --jinja --port 8080
```

Thinking is controlled per request with `reasoning_effort` (`off`, `low`, …,
`high`; the default is `high`). Qwen's sampling: thinking temperature 1.0,
top_p 0.95, top_k 20; non-thinking temperature 0.7, top_p 0.8, top_k 20,
presence_penalty 1.5.

Checked end to end with these files: code generation, an OpenAI-style tool call,
and an image question (a test image of a yellow rectangle and a red circle on
blue was described correctly).

## Method and code

Pipeline and measurements: [rromenskyi/quant-ternary](https://github.com/rromenskyi/quant-ternary),
`qwen35-quant/poc/qwen4_gguf_pipeline.sh`. Read the
[base model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) for its intended use
and limitations, which apply here unchanged.

## The IPSupport local-AI stack

Local-first AI tools for macOS by [IPSupport](https://www.ipsupport.us) — nothing
leaves your Mac.

- **[LLMTray](https://www.ipsupport.us/llmtray/)** — your local AI
  workstation for macOS: chat with local LLMs, generate and edit images, make
  music, run agents, and serve an OpenAI-compatible API. Downloads models from
  Hugging Face in-app, with per-model profiles.
- **[IPSupport Code](https://ipsupport-llc.github.io/ipsupport-code/)** — your
  AI coding agent for real repositories: analyze, fix, test, report.

Runs in LLMTray for Windows as a chat model (llama.cpp b13016+), and its MLX sibling in LLMTray for macOS, with vision.

## Disclaimer

This repository contains a quantized conversion of a third-party model,
provided **"as is", without warranty of any kind**, express or implied.
IPSupport LLC did not train the model and is **not responsible for its
content, outputs or behavior, or for any damage, loss or liability** arising
from its use. You are responsible for evaluating the model and for how you
use it, including compliance with applicable laws and with the base model's
license and terms.

## License

Licensed under the **Apache License 2.0**, the same license as the base model —
see [`LICENSE`](LICENSE).

Modified from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B):
converted to GGUF and quantized with an importance matrix and a per-component
type recipe (two variants); the vision encoder (mmproj) and the MTP layer
converted to separate `Q8_0` files. The weights in this repo are therefore
modified versions of the original, not the original files.
