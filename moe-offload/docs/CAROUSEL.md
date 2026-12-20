# Weights on disk, round two (2026-12-15)

Goal: run models that don't fit this Mac's memory from LLMTray, MoE and
dense alike, with the runtime itself checking how much memory is free
instead of the user freeing it by hand. Follows FINDINGS.md (the October
prototype) and the fork's first `--experts-on-disk` (pinned in LLMTray at
0b4c566).

Machine: MacBook Air M5, 24 GB (25.77 GB reported), Metal limit 19.07 GB,
macOS 27. Runtime: fork worktree `moe-carousel` in a scratch venv with
LLMTray's runtime pins (mlx 0.32.4, transformers 5.24.0, Python 3.14).
Greedy decoding, 100 tokens, `scripts/prompt_code.txt`. Other sessions
were building and running VMs on the same Mac all along: single runs vary
by up to 2x, so every comparison below is round-robin (`scripts/ab.py`:
each round runs every variant once, in turn) and reports medians.

## 1. What others do (read 2026-12-15)

Same base everywhere: dense part resident, routed experts read from SSD on
demand into a per-layer LRU cache, next layer's experts guessed by
applying its router to the current layer's input.

| project | GPU cache | router wait | notable |
|---|---|---|---|
| [maxMLX](https://github.com/notagentdev/maxMLX) (Apache-2.0) | per-layer slot arrays, written with MLX indexed assignment; `gather_qmm` over slots | "speculate and verify": a GPU-side expert-to-slot table, no CPU sync in a token; a miss rolls KV/recurrent caches back one step, loads, reruns; falls back to per-layer sync when redos get frequent | auto cache size as a share of memory; Ornith-35B-A3B on M1 Max 66.6 tok/s resident, 15.1 at a 60% slot cache |
| [Jakevin/moe-offload](https://github.com/Jakevin/moe-offload) (Apache-2.0) | slot arrays allocated once in MLX; a C pthread pool `pread`s misses straight into their memory | one `mx.eval(indices, next_guess)` per layer | next-layer guess recall 84-97% (top-10..24); v1 profile: 41% of a token in Python and syncs |
| [bdaniel/mlx-moe](https://github.com/bdaniel/mlx-moe) (MIT) | stacked per-layer capacity | none: a missing expert is dropped and the rest renormalized (not exact) | experts swapped between tokens; pinned hot experts from a profile |
| [moe-stream-mac](https://github.com/hatim-mlf/moe-stream-mac) | per-expert arrays, fresh buffers | per-layer wait | guess recall 83/94/97% at 8/12/16; reply 6-7 tok/s vs 49 resident (35B) |
| [expert-sniper](https://github.com/walter-grace/expert-sniper) | per-step stack | per-layer eval | router nudged towards cached experts (changes output) |
| llama.cpp [`--moe-cache-mib`](https://cloudmash.blog/posts/moe-expert-offload-lru-cache-consumer-gpu/), [#27861](https://github.com/ggml-org/llama.cpp/pull/27861), [#25294](https://github.com/ggml-org/llama.cpp/pull/25294), [RFC #23324](https://github.com/ggml-org/llama.cpp/discussions/23324) | fixed slot buffer + id-to-slot table read by the matmul | GPU remaps ids to slots; the Metal PoC waits on a shared event for a CPU sidecar | Metal wires buffers, so "trust OS paging" fails on Apple Silicon |
| [DeepInfer-Mac](https://arxiv.org/html/2610.36564v2) | preallocated slots, reads straight into them | per-layer | one LRU over all layers fails on the layer cycle (36.5% hits vs 59.6% optimal); evicting by expected next use; guesses enter at low priority |

Papers on the guess: Eliseev & Mazur 2023 ([2312.17238](https://arxiv.org/abs/2312.17238)), MoE-CORE ([2610.01950](https://arxiv.org/html/2610.01950v1)), PreScope ([2509.23638](https://arxiv.org/html/2509.23638v1)). Dense layers: nobody streams them in MLX; "LLM in a flash" ([2312.11514](https://arxiv.org/abs/2312.11514)) relies on FFN sparsity.

## 2. Where a token's time goes (Ornith-1.5-35B-A3B, 256 experts, top-8, 40 MoE layers)

- **The wait for the router at every layer is the main cost**, not the
  expert matmuls and not (with a warm file cache) the reads. With every
  expert in memory, offloaded Ornith runs at 10.7-13.7 tok/s against
  18-31.7 tok/s as a plain model (same rounds). `scripts/gather_vs_each.py`
  (synthetic Ornith-shaped experts, a sync after each of 40 layers,
  order alternated): per-expert `quantized_matmul` 25.5 ms/step,
  `gather_qmm` over a slot array 26.3 ms/step, about 0.6 ms per layer
  either way. Without the per-layer sync the same work is 4-8 ms.
- `scripts/profile_decode.py`: the time inside the offloaded layer is the
  GPU wait in `mx.eval(indices)`; Python bookkeeping is small.
- "Speculate and verify" (maxMLX) removes that wait only when a whole
  token hits: h^(8 x 40) for a per-expert hit rate h. At 50% of the
  experts kept (h ~ 0.86) that is ~0. It pays only for a model slightly
  bigger than memory. Not built.
- What does help: verifying several tokens per pass. Ornith's own MTP head
  (1 draft) through the offloaded model: 10.7 -> 16.0 tok/s with all
  experts kept, 10.3 -> 11.2 at 25% (`data/ab_mtp_ornith.jsonl`). DFlash2
  drafters (7 tokens) exist for Ornith, Qwen4-35B-A3B, Inkling 2 Mini: the
  next step.

## 3. Changes and their effect (round-robin medians, `data/ab_*.jsonl`)

| change | Ornith 25% | Ornith 100% | note |
|---|---|---|---|
| fork 0b4c566 (released) | 8.7 | - | per-expert arrays, F_NOCACHE |
| reads into numpy buffers, 16 threads | 9.3 | - | |
| + read ahead by next router | 9.9 | - | +8% cold |
| + through the OS file cache | 12.1-12.4 | 13.7 | only while the file fits RAM |
| slots read into in place, `gather_qmm` | 9.4 vs 9.4 | 9.9 vs 11.5 | same speed (the sync dominates); fixed memory, no new arrays |
| + `mx.async_eval` of each layer's experts | 10.8 -> 11.6 | 10.9 -> 12.6 | GPU runs while the next layer is built |
| + MTP head (1 draft) | 11.2 | 16.0 | |

The machine was shared with other sessions' builds and VMs throughout; a
plain in-memory Ornith measured anywhere from 14 to 33 tok/s across
batches. Compare within a table row, not across tables.

Greedy output is the same text as the in-memory model in every run without
MTP. With MTP and less than all experts kept, the text differs (Ornith,
first at token 54, where the in-memory top two logits are 22.125 and 21.5).
Not from offloading: at that point a 1-token and a 2-token (verify) step
both pick the in-memory token (`verify_step.py`), and FrogNano fully in
memory also differs with MTP from greedy without it (token 131 of the code
prompt, `gen_ids.py`). MTP in the fork isn't bit-exact against plain greedy
decoding; a separate question.

Prefill of a 2547-token prompt at 25%: 0b4c566 122/161 tok/s, new 129/150
(two rounds, `data/prefill_long.jsonl`): no regression; decode 4.3-5.3 vs
6.4-7.7.

Tried and dropped:
- Whole MoE layers kept as they are, the rest offloaded (fewer syncs):
  no gain at 25% or 50% (`data/ab_resident_ornith.jsonl`).
- One LRU over all layers (my first budget): wrong for a layer cycle, as
  DeepInfer-Mac measured; replaced by per-layer LRUs sized from one budget.
- Writing slots with MLX indexed assignment: copies the whole stack
  (`donate2.py`: 0.3 ms for 2 MB, 2 ms for 134 MB per write). `pread` into
  the array's own memory (`memoryview` of an evaluated array is writable)
  works and the GPU sees it (`slot_write.py`).

## 4. Free memory, measured by the runtime

`mlx_lm/memory_status.py`: available = free + file cache + purgeable pages
(`host_statistics64`), capped by the kernel's own estimate
(`kern.memorystatus_level`); spare = available less 5% of RAM; pressure from
`kern.memorystatus_vm_pressure_level`.

- The kernel's estimate alone was too generous: it counts other apps'
  memory it could compress. Taking it pushed apps into swap (Muse Glimmer
  run: swap up to ~10 GB). With the strict measure the same runs left swap
  flat or lower.
- `--experts-on-disk auto`: the experts kept follow the GPU limit and the
  spare memory (less the weights still to load), checked every 0.5 s at the
  first MoE layer; resized only on a real change (down by 15%+ or under
  pressure; up by 25%+ at most every 30 s), old slots released with
  `mx.clear_cache()`. A model that fits loads as it is.
- A first server run shrank 127 -> 95 -> 54 -> 7 -> 5 slots on its own: MLX's
  buffer cache (old slots, temporaries) counted as taken memory, each
  shrink freed more into it. Fixed: MLX's cache counts as free, resizes
  release with `mx.clear_cache()`, shrinking under pressure at most every
  5 s, never under 2 x top-k slots.
- After the fix, a 3 GB ballast taken mid-generation (`server_ballast.log`):
  172 slots -> 125 -> 106 while held, 155 thirty seconds after release;
  1500 tokens at 9.3 tok/s, swap flat.
- Ornith with 12.6 GB spare: 158 of 256 slots (6.8 GB), 9.6 tok/s; through
  `mlx_lm.server --experts-on-disk auto --layers-on-disk auto` with MTP:
  112 slots, 9.3-11 tok/s, swap went down during the run.

## 5. Layers on disk (dense models)

`mlx_lm/layer_offload.py`, `--layers-on-disk SHARE|auto`: the layers that
don't fit are spread over the model, read past the file cache (a token reads
them all in turn; caching that cycle only pushed apps out) into a ring of
three layer-sized arrays, two layers ahead. Memory stays flat over a run
(`scripts/dense_mem.py`).

| model | weights | layers from disk | memory | tok/s |
|---|---|---|---|---|
| Qwen3.8-27B 4-bit | 15 GB | 32 of 64 (share 0.5) | 9.97 GB active, 11 GB footprint | 0.78 |
| Muse Glimmer 30B VL | 20 GB (> 19.07 GB GPU limit) | 36 of 52 (auto) | 10.35 GB | 0.44 |

Greedy token ids match the in-memory model for FrogNano-4B (qwen3_5:
hybrid, cache passed positionally) with half and with all of its layers on
disk (60 tokens). Muse Glimmer did not run on this Mac before. Bound by reading ~13 GB a token
at ~6 GB/s; nothing in MLX projects streams dense layers to compare with.

## 6. Scripts and data

- `scripts/bench_fork.py`, `scripts/ab.py` (round-robin), `scripts/predict_misses.py`, `scripts/profile_decode.py`, `scripts/expert_compute.py`, `scripts/gather_vs_each.py`, `scripts/dense_mem.py`
- `data/fork_base_lfm.jsonl`, `data/fork_ahead_*.jsonl`, `data/ab_*.jsonl`, `data/predict_*.json`, `data/auto_ornith.jsonl`, `data/mtp_divergence.jsonl`, `data/dense_qwen38_27b.log`, `data/dense_glimmer.log`, `data/server_auto_ornith.log`; `scripts/slot_write.py`, `scripts/donate2.py`
