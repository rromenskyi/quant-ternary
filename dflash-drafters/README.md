# DFlash 2 drafters on Apple Silicon (2026-12-15)

DFlash / DFlash 2 (z-lab, arXiv 2602.06036) are block drafters for
speculative decoding: a few attention layers read the target's hidden states
at some of its layers and propose up to `block_size - 1` tokens in one pass;
the target verifies them in one forward. Support is in
ipsupport-llc/mlx-lm#75 (`mlx_lm/models/dflash.py`, `dflash_generate_step`,
server `--draft-model`), written from z-lab's MIT reference
(github.com/z-lab/dflash, `dflash/model_mlx.py`).

Machine: MacBook Air M5, 24 GB. Runtime: the fork at 630cf3e / 7b121ca, mlx
0.32.5. A model download ran during most runs: compare within a round only.

## Ornith 1.5 35B-A3B + jzinno/Ornith-1.5-35B-A3B-DFlash2

Target `roman220220/Ornith-1.5-35B-A3B-gptq-mlx-jang-small`,
`--experts-on-disk auto`, greedy, 200 tokens, code prompt, round-robin:

| | round 1 | round 2 |
|---|---|---|
| plain | 7.1 tok/s | 7.7 tok/s |
| MTP head (1 draft) | 10.0 | 11.1 |
| DFlash 2 (adaptive block) | 10.4 | 12.4 |

Before compiling the drafter's convolution and selector, DFlash 2 was behind
MTP (12.1/13.2 against 12.8/16.9 in another pair of rounds).

- Acceptance with a fixed 15-token block: 2.67-3.11 drafts per verify
  (the author reports ~4 accepted length on CUDA, which counts the bonus
  token): the context alignment is right.
- Draft pass: layers 21 -> 13 ms and selector 14 -> 8 ms once compiled.
- Quantizing the drafter: pass 31 / 26 / 21 ms at bf16 / 8 / 4 bit,
  accepted 3.11 / 2.83 / 2.25. Not worth it: kept bf16 (1.05 GB).
- With experts on disk, verifying a block costs about linearly in its
  length (2 tokens 54 ms, 8: 370 ms, 16: 627 ms): more distinct experts to
  read. The adaptive block length (DraftLength) keeps it short.
- Greedy text can differ from plain decoding after many tokens, as with the
  MTP head (batched verify numerics). Fully in memory the MTP head does the
  same (FrogNano, token 131).

Published as `roman220220/Ornith-1.5-35B-A3B-DFlash2-mlx` (unchanged weights,
card in `cards/`); LLMTray pairs it with Ornith (llmtray#456).

## Qwen4-35B-A3B + RadixArk/Qwen4-35B-A3B-Dflash2

Our `roman220220/Qwen4-35B-A3B-gptq-mlx-jang` (34 GB) runs on the 24 GB Mac
with experts on disk (auto) and mmap'd n-gram tables: 5.9 tok/s plain in a
7.5 GB footprint, 6.4 with its MTP head (10 GB). That needed fork #76 (its
`layers.moe` SwitchGLU had not been offloaded: all 21 GB of experts loaded).

The RadixArk drafter expects 2048-wide states per target layer; Qwen4's
layers output 4 hyper-connection streams (8192). Accepted drafts per verify
(7-token block, 60 tokens) by the reduction tried:

| layer states | final mixer | mean / sum / first stream |
|---|---|---|
| layer outputs (ids as given) | 1.28 | 1.59 |
| layer inputs (ids - 1) | 1.52 | 1.81 |

None is near Ornith's ~3.

### What sglang captures (read at the drafter's commit c19e9c7)

- `spec_aux_hidden_state.py`: "the Muse target captures before each
  layer" — sglang targets capture the hidden state at the *input* of each
  listed layer (only Muse drafts get their ids shifted by one).
- Qwen4's layers (`models/qwen4_exp.py`) don't pass the capture into
  their boundary; a layer's input there is 4 hyper-connection streams, and
  the only 2048-wide state is what a hyper-connection mixes for the next
  sub-block.

Tried in MLX (`scripts/q4mix.py`, the mixed output of a layer's
`attn_hyper_connection` / `mlp_hyper_connection`, 7-token block, 80 tokens):

| state | accepted drafts per verify |
|---|---|
| attention mix of layer id | 1.33 |
| **attention mix of layer id + 1** | **2.29** |
| attention mix of layer id + 2 | 0.93 |
| MLP mix of layer id / id + 1 | 1.03 / 1.08 |

The attention mix of the next layer (the mixed input right after the listed
layer) is clearly the closest. With it, Qwen4 with experts on disk and the
adaptive block (`scripts/q4speed.py`, 150 tokens, two rounds): DFlash 2
4.3 / 3.0 tok/s, its own MTP head 4.6 / 6.7. Verifying a block reads many
experts and n-gram rows; at 2.3 accepted it doesn't pay. Not shipped: Qwen4
keeps its MTP head.

## Scripts and data

- `scripts/try.py` (plain / MTP / DFlash runs), `scripts/accept.py`
  (acceptance per verify), `scripts/costs.py` (verify and draft times),
  `scripts/qdraft.py` (quantized drafter), `scripts/split.py` (draft pass
  split), `scripts/q4load.py` (Qwen4 load and memory trace),
  `scripts/q4reduce.py` / `scripts/q4shift.py` (Qwen4 drafter inputs).
- `data/rr_round1.log`, `data/rr_compiled.log` (Ornith round-robins),
  `data/qwen4_*.log` (Qwen4 traces and drafter-input tries).
