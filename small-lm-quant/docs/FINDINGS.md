# Findings: MiniCPM5 2B, Granite 4.2 3B, Nanbeige4.3 3B -> GGUF (imatrix) and MLX (GPTQ)

2026-12-25, one A100, about 2 h 50 min of pod time. All three Apache 2.0, text only, ChatML, optional thinking.
The aim was a model that runs in 3 GB with llama.cpp; Aion 1.0 Instruct had turned out weak.

## 1. Memory (llama-server b13642, all layers on the GPU, 8-bit KV cache; `poc/mem.sh`)

| build | context | GPU | GPU + CPU |
|---|---|---|---|
| MiniCPM5 Q5_K-jang | 32K | 2.63 GB | 2.97 GB |
| MiniCPM5 Q4_K-jang | 32K | 2.50 GB | 2.84 GB |
| Granite Q4_K-small | 8K / 32K | 2.49 / 3.60 GB | 2.67 / 3.81 GB |
| Nanbeige Q4_K-jang | 8K / 32K | 3.78 / 6.25 GB | 4.36 / 6.86 GB |
| Nanbeige Q5_K-jang | 32K | 6.43 GB | 7.04 GB |

Nanbeige runs 22 layers twice and keeps a cache per pass, so its cache is that of a 44-layer model.

## 2. Loss

GGUF in `gguf_results.json` (PPL ratio, KL, same top token), MLX in `mlx_results.json` (KL, same top token,
PPL, BF16 PPL); the cards are generated from them. Languages = WMT24++ ru, zh, de, es, fr, ja.

- **MLP at 5 bits instead of 4 in MLX** (attention 6, embedding 4, output 6) costs 0.2-0.3 GB. MiniCPM5: PPL
  +0.8 / +1.0 / +1.1 % against +3.8 / +6.0 / +3.6 %. Granite: +2.3 / -0.2 / +1.5 % against +4.1 / +2.4 / +3.1 %.
- **Q3_K-small is not worth publishing**: up to +20 % (MiniCPM5), +11 % (Granite) on languages, KL 0.45 (Nanbeige).
- **Nanbeige loses more at the same bits** (Q8_0 KL 0.025 / 0.038 / 0.069). BF16 against itself with flash
  attention off gives KL 0.003 / 0.008 / 0.003, so this is real; the likely reason is that each layer's error
  counts twice. The same test moves PPL by +1.8 / +0.8 / +2.0 %: its PPL can't rank builds, KL can.
- **Nanbeige's small MLX builds fail on languages**: 6/4 +46 %, 6/5 +18 %; 6/5 with an 8-bit embedding still
  +8 % (KL 0.147). Only 8/6 is published (KL 0.024 / 0.013 / 0.015).

## 3. Answers (`poc/tryout.py`, 18 prompts, one run each; all answers in `answers/`)

- Without thinking MiniCPM5 is poor and in Russian unusable ("a KV cache is a sandwich"). With thinking its English,
  code, JSON and tool calls are fine; its Russian stays bad and quantized builds mix in Chinese.
- Granite with thinking is the best fit under 4 GB, with readable Russian, but thinks for a very long time: a
  one-line bug, 8 seeds, limit 8000 tokens (`poc/loops.py`): BF16 769-7853, 6/5 1738-7655, 8/6 hit the limit twice.
- Nanbeige writes best, Russian included.
- **mlx_lm.server applies no top-k or min-p**, llama-server defaults to 40 and 0.05. Without them MiniCPM5 in MLX
  put stray symbols and Thai letters into Russian; the 6/5 build with them did not. The cards recommend both.

## 4. Practical

- Released mlx-lm 0.32.2 runs all three with tool calls; no fork needed.
- `check_port.py` needs MLX memory and cache limits: the growing KV cache leaves freed buffers of every
  size and filled 80 GB, which killed other jobs on the card twice.
- `set -E` in the scripts, or the ERR trap is silent for failures inside functions.
- Kaggle ignores "make public" until it has processed the first variation; repeat until an anonymous request works.

Not done: benchmarks, speed on a Mac, Nanbeige's DFlash2 drafter.
