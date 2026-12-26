# Findings: Microsoft Aion 1.0 Instruct 2.3B -> GGUF (imatrix) and MLX (GPTQ)

2026-12-25, on an A100. MIT license, text only, eight languages.

## 1. Architecture

28 layers, 2048 wide, 24 query and 8 key/value heads of 128, RMSNorm on each query and key head, SwiGLU
MLP of 8192. 21 layers have a 2048-token sliding window with plain RoPE, 7 see everything with YaRN
(factor 16). The embedding is tied to the output: 410 M of 2289 M parameters.

llama.cpp supports it since PR #34205 (2026-12-17). The MLX port (our fork) was checked against
Microsoft's Transformers code, BF16 weights in fp32, 4096 tokens: KL 2.8e-7 in one pass, 2.6e-7 through
the cache in uneven pieces, the same past the window.

## 2. GGUF

20 x 1024 tokens each, against BF16; text = wikitext-2 test, code = Python standard library,
languages = WMT24++ in de, es, pt, it, fr, zh, ja.

| file | GB | PPL text / code / languages | KL text / code / languages |
|---|---|---|---|
| Q8_0 | 2.44 | 0.0 / +0.2 / +0.1 % | 0.0019 / 0.0015 / 0.0019 |
| Q6_K-jang | 2.10 | -0.2 / -0.7 / -0.2 % | 0.0033 / 0.0033 / 0.0036 |
| Q5_K-jang | 1.91 | +0.1 / +0.3 / +0.3 % | 0.0041 / 0.0031 / 0.0040 |
| Q4_K-jang | 1.79 | +0.4 / +0.4 / +0.8 % | 0.0087 / 0.0060 / 0.0085 |
| Q4_K-small | 1.46 | +1.2 / +0.5 / +1.1 % | 0.0130 / 0.0094 / 0.0127 |

## 3. MLX

20 x 512 tokens each, against BF16 in MLX. Bits: attention / MLP / embedding.

| build | GB | PPL text / code / languages | KL text / code / languages |
|---|---|---|---|
| GPTQ 8 / 6 / 8 (published) | 2.1 | 0.0 / -0.2 / 0.0 % | 0.0024 / 0.0018 / 0.0021 |
| GPTQ 8 / 4 / 8 | 1.7 | +1.4 / +1.0 / +1.4 % | 0.0229 / 0.0189 / 0.0193 |
| GPTQ 6 / 4 / 6 (published, small) | 1.5 | +1.3 / +0.9 / +1.3 % | 0.0244 / 0.0207 / 0.0206 |
| plain rounding 8 / 4 / 8 | 1.7 | +10.9 / +8.6 / +6.3 % | 0.1489 / 0.1348 / 0.1183 |

- GPTQ matters far more here than on Dory 2.0: KL is 6-7 times lower than plain rounding at the same bits.
- The 4-bit MLP sets the error: 6 instead of 8 bits for attention and embedding cost almost nothing.

## 4. Practical

- Calibration has the model's languages: half wikitext + code, half Aya prompts and answers in its chat
  format (`poc/make_data.py`). German has only 180 usable Aya rows, Italian 358.
- `auto_map` must go from the MLX `config.json`: with it, Transformers asks to run Microsoft's code when
  the tokenizer loads, and a server hangs on that question.
- All builds and both BF16 references answered 7/7 prompts (`poc/smoke.py`).
- The first run was on a shared DGX Spark and starved it of memory: `docker --memory` does not cap GPU
  allocations on unified memory.

Not done: benchmarks, speed on a Mac.
