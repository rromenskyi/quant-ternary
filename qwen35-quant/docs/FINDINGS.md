# Qwen3.5 family (qwen3_5, qwen3_5_moe): findings

One pipeline, `poc/qwen35_mlx_pipeline.sh` (README), for dense and MoE
checkpoints. Models: FrogNano-4B-2609 (dense, below), Ornith-1.5-35B-A3B
(MoE, at the end).

## 0. GPTQ codes vs `mlx_lm.convert` (2026-10-06)

The cross-project write-up: [`docs/GPTQ_EXACT_CODES.md`](../../docs/GPTQ_EXACT_CODES.md).

The calibrate-then-`mlx_lm.convert` flow (this project's and the earlier
ones: Nemotron, Gemma 4, FrogNano) assumed that MLX re-quantizing GPTQ's
on-grid weights re-derives the same codes. It doesn't, in general: MLX
recomputes each group's scale and bias from the group's min and max, and
GPTQ's error feedback (later columns of a group absorb earlier columns'
rounding error) often leaves the extreme codes 0 and 2^b - 1 unused, so the
re-derived grid is narrower and some codes move by one step. Measured on a
tiny random qwen3_5_moe in the dry run: a 3-bit expert tensor had 7.8 % of
its codes changed; 12.5 % of all packed words differed. At 8 and 6 bits the
differences were bf16 rounding only.

Fix: `gptq_qwen35.py` saves GPTQ's scale and bias per group, and
`convert_mlx.py --gptq-work` rewrites the decoder's quantized tensors after
`mlx_lm.convert` with GPTQ's exact codes (packed as MLX packs them: a
little-endian bit stream in uint32 words, verified bit for bit against
`mx.quantize` for 2, 3, 4, 5, 6 and 8 bits), scales and biases. After the
fix the MLX dequantized weights equal GPTQ's to bf16 rounding (2.4e-4 at a
3-bit step of 2e-2). The FrogNano release predates the fix.

# FrogNano-4B-2609

Base: [microsoft/FrogNano-4B-2609](https://huggingface.co/microsoft/FrogNano-4B-2609)
(Qwen3.5-4B architecture, `qwen3_5`, 4.66 B parameters: 32 decoder layers,
24 Gated DeltaNet linear-attention + 8 gated full-attention (3:1), dense MLP
2560 -> 9216, tied 248 320-token embeddings, a 333 M-parameter Qwen3-VL vision
tower, one MTP layer). Released: `roman220220/FrogNano-4B-2609-gptq-mlx-jang`.

## 1. Recipe search (2026-10-05)

GPTQ (`poc/gptq_qwen35.py`), sequential over the decoder, 64 x 512 tokens of
wikitext-2 train, group 64, MLX affine grid (`gptq_nbit(scheme="affine")`
from `nemotron-extreme-quant/poc/gptq.py`). Perplexity on wikitext-2 test,
40 x 512 tokens (`poc/ppl_hf.py`, decoder on-grid, embeddings bf16):

| Recipe (attn / linear attn / MLP) | PPL | vs bf16 |
|---|---|---|
| bf16 | 12.3656 | — |
| 8 / 6 / 3 | 13.3771 | +8.2 % |
| **8 / 6 / 4** | **12.5209** | **+1.25 %** |

Nemotron 3 Nano 4B's `jang-dense` (8 / 6 / 3) cost only +4.5 % there; here
the MLP is ~2.26 B of the 3.5 B decoder parameters, and 3 bits on it cost
8 %. 4 bits on the MLP is ~0.3 GB more for 7 points of perplexity: released.

Calibration time on one L40S: 285 s per run (PyTorch fallbacks for the gated
delta rule and causal conv1d -- flash-linear-attention wanted a newer Triton
than torch 2.6 ships, causal-conv1d's wheel didn't match; not needed at 4B).

## 2. MLX conversion

`poc/convert_mlx.py`: the decoder at the recipe's bits (the GPTQ codes
reproduce exactly), embeddings 8-bit RTN, `in_proj_a` / `in_proj_b` bf16,
vision tower 8-bit except its position embedding. 3.2 GB, 6.08 bits per weight
overall (3.5 GB with the tower in bf16). MLX perplexity: **12.5476 (+1.5 %)**;
the 0.03 over the HF number is the 8-bit embeddings.

The first releases didn't carry the MTP layer (mlx-lm's qwen3_5 dropped `mtp.*` then); since 2026-10-07 it is a pipeline step (§4a).

### Vision tower at 8 bits: the position embedding stays bf16

`--vision-bits 8` on the whole tower: features at cosine 0.76 mean (0.26 min)
against HF. Cause: `fast_pos_embed_interpolate` builds the interpolation
weights with `dtype=self.pos_embed.weight.dtype`, which for a quantized
embedding is uint32 -- the bilinear weights round to 0 / 1. With `pos_embed`
kept bf16 and every other tower layer at 8 bits: cosine 0.9909 mean (bf16
tower: 0.9938), same image answer, 0.3 GB less. Released that way.

## 3. Vision in MLX (mlx-lm fork, PR ipsupport-llc/mlx-lm#23)

Stock mlx-lm (and our fork's main) load qwen3_5 text-only: `sanitize` drops
`model.visual.*` and `save_config` drops `vision_config` (the same bug fixed
for Gemma 4 earlier). The fork branch `qwen3-5-vision` adds the Qwen3-VL
vision tower (ported from mlx-vlm 0.7.3, MIT), interleaved mRoPE in the
full-attention layers, Qwen2VL-style preprocessing without torch, and the
server path.

Checked against HF transformers 5.18 on one 640 x 480 image (`poc/check_mlx.py`
plus the pod script that saved `ref_vision_feats.npy`):

- pixel_values: max abs diff 3.7e-9; grid (1, 30, 40) identical;
- 3D positions and the rope delta (-280) identical to `get_rope_index`;
- vision features: cosine 0.9938 mean, 0.795 min. Not a porting error: MLX
  bf16 vs MLX fp32 gives the same spread (0.895 min) on low-norm tokens
  (uniform background patches), and fp32 vs HF is 0.9955 mean;
- the 8/6/4 model describes the image as HF bf16 does.

Images are capped at 1 MP (the checkpoint allows 16.7 MP, i.e. up to ~16k
tokens per image).

## 4. Speed and memory

MacBook Air M5, 26 GB, MLX 0.32.3: 38.1 tokens/s decoding, 3.92 GB peak
(short prompts; LLMTray had Gemma 4 E2B loaded at the same time, so this is
a lower bound).

## 4a. The MTP head (2026-10-07)

Qwen3.5 checkpoints carry a multi-token-prediction head (`mtp.*`: `fc` over
[normed embedding of token t+1, normed hidden state at t], one full-attention
decoder layer like the backbone's, a norm; the output head is shared). Our
first releases dropped it. The mlx-lm fork drafts with it since
ipsupport-llc/mlx-lm#27 (self-speculative decoding, drafts checked against the
backbone's own samples, so any temperature and the same output).

What the head needs, measured on FrogNano-4B (M5, greedy unless said):

| Question | Answer |
|---|---|
| Which hidden state goes in | the backbone's **final (normed)** one: first-draft acceptance 0.89 vs 0.83 before the norm |
| Chaining a second draft | on the head's own output after `mtp.norm` (2.11 vs 1.97 accepted per step at 3 drafts) |
| Bits | RTN 4-bit = RTN 8-bit (1.62 / 0.96 accepted per step, code / Russian); 68 MB |
| Draft length | fixed 2–3 drafts made sampled text **slower** (×0.65–0.95); the fork picks 0–3 per step from measured acceptance and step time (`DraftLength`): never below ×1.0 in these runs (the head's prefill pass is a small fixed cost) |
| A smaller draft vocabulary | dropped: the head's step is ~80 % output head (248K vocabulary), but Qwen's Russian tokens sit at ids > 150K, and a corpus-free cut (low ids, or ids seen in the chat) took Russian acceptance from 0.96 to 0.17–0.44 |
| Memory | +0.1 GB peak at a 16K-token prompt (the head's KV cache is quantized like the backbone's) |

Speed with the head (FrogNano, decode tok/s vs plain): code ×1.37–1.54
greedy, ×1.09–1.32 at temperature 1.0; English text ×1.21 / ×1.08; Russian
×1.17 / ×1.03.

**In the pipeline** the head is calibrated after the last decoder layer, on
what it reads at inference: the calibrated backbone's final hidden states
(`hidden.pt`) and the embeddings of the next tokens. GPTQ like any layer,
recipe key `mtp` (or `mtp_fc`, `mtp_attn`, `mtp_mlp` / `mtp_shared`,
`mtp_experts_gate_up`, `mtp_experts_down`; `bits_for` falls back to shorter
prefixes). The layers' resume key leaves the head's bits out, so another head
recipe recalibrates only the head. `convert_mlx.py` writes its exact codes and
moves it to `model-mtp.safetensors`: an installed model gets the head as one
file. `check_mlx.py` measures first-draft acceptance (`--min-mtp-accept`,
default 0.5).

**Raw head norms.** Qwen3.5's norms are zero-centered in the checkpoint
(MLX adds 1). #27 told a raw head from a converted one by the values ("near
0"); a trained head's aren't (FrogNano's raw `mtp.norm` averages 2.58), so the
first pipeline build loaded the head without its 1s and the check measured
acceptance **0.000**. Fixed in ipsupport-llc/mlx-lm#28: by the tensor names
(raw: `mtp.*`; converted: `language_model.mtp.*`).

**FrogNano results** (GPTQ 4-bit head): first-draft acceptance 0.885 on
wikitext-2 test, 0.913 on the Python stdlib, with the backbone of the same
build. The previously published backbone predated the exact-codes fix (§0);
on it the new head reached only 0.837 / 0.851, so the whole new build was
published (PPL 12.551, +1.5 %, as before) and the repo's history squashed
(HF's `usedStorage`, which LLMTray showed as the size, counted the replaced
3.4 GB file too).

**Ornith results.** The head (one MoE layer, 256 experts; 476 MB at 4 bits)
was calibrated on the 8/6/6/3 build. On that build's own backbone: 0.761 /
0.824; on the published 8/6/6/3 weights 0.808 / 0.811 and on the published
2/3-bit "small" weights 0.854 / 0.827 (one base model, so one head file
serves both repos; the published backbones were kept, only the head and the
index were uploaded). The new 8/6/6/3 build's perplexity: +5.6 % text,
+15.3 % code (published: +6.8 / +15.7). Speed on a Mac isn't measured: on a
26 GB Mac the 17 GB model fills the default GPU limit, and the head (0.48 GB)
leaves no room for the prompt cache there.

## 4b. An ipsupport-code LoRA for FrogNano (2026-10-07)

`lora/lora_pipeline.sh`: the agent's own conversations, LoRA, merge, the
MTP head retrained, the release pipeline, a behavior gate.

**Data** (`lora/build_dataset.py`, `lora/synth.py`; private HF dataset
`roman220220/ipsupport-code-sft`). The earlier Nemotron dataset was lost
with its pods: rebuilt from `~/.config/ipsupport-code/traces.jsonl` (863
goals, 5,433 tool calls). A captured real request gives the system prompt
and the 8 tool schemas (`file`, `run`, `git`, `web`, `help`, `calc`,
`done`, `agent`; every call `{"action", "params"}`).

- One goal = one conversation; 720 episodes -> 511 kept (60 duplicates).
- Malformed calls (unknown tool / action, missing params, params as a JSON
  string...) and their error observations are cut out: the corrected call
  that followed stays. Actions the schema doesn't list (parser leakage the
  agent repaired, e.g. `shell\n<parameter=command>...`) drop the episode;
  an empty action of a single-action tool becomes that action. The agent's
  stand-in final ("(done — finished without a written summary...)") drops it.
- 225 of them are plain replies **with the tools available** — the case
  the Nemotron LoRA never saw (§2.5 of nemotron-extreme-quant: it called
  tools on "привет").
- Real traces barely use git (≤ 3 calls per action), calc, help, done,
  agent, web.stackexchange: 243 synthetic conversations cover them (RU/EN,
  one language per conversation; a few scenarios have fewer distinct
  combinations than `--per-scenario`). The `help` lessons start from a
  deliberately wrong call; that turn is marked `"weight": 0` and kept out
  of the loss (added after this release: its adapter learned from it too).

**Training** (`lora/train_lora.py`): rendered with FrogNano's own template
(tool arguments as objects, as mlx_lm.server passes them); loss on the
assistant turns after their think block only (the data has no reasoning:
the template's empty `<think></think>` stays out of the loss). Attention
only (full-attention q/k/v/o, delta-rule in_proj_qkv / in_proj_z /
out_proj; MLP untouched: adapting both cost Nemotron-Nano-4B its coding),
r 16, alpha 32, lr 1e-4, 2 epochs, 729 conversations up to 16K tokens.
12.4 M trainable parameters; ~30 min on an A100.

| | held-out loss | bf16 PPL text | bf16 PPL code |
|---|---|---|---|
| FrogNano | 0.8045 | 12.369 | 3.166 |
| + LoRA | **0.5992** | **12.166** | 3.171 (+0.15 %) |

Coding perplexity held; text got better.

**The MTP head** sits on hidden states the LoRA moved: the base's head on
the merged model (requantized by the pipeline) drafts 0.865 / 0.894 first
tokens right (wikitext / stdlib) against 0.885 / 0.913 on the base.
`lora/train_mtp.py` retrains it on the merged backbone (frozen): the
agent's conversations plus wikitext / code chunks, the head's own task
(hidden at t + token t+1 -> token t+2), lr 5e-5, 2 epochs, ~35 min on an
A100. Teacher-forced top-1 on the held-out conversations went 0.556 ->
0.967, but that counts the system prompt and tool schemas, which the head
memorizes and which are never drafted. On plain text the requantized head
drafts **0.776 / 0.850** (wikitext / stdlib) against the old head's 0.865 /
0.894. Released with the retrained head (the user's call: the model serves
the agent); the honest measure would be acceptance on the agent's own
answers only, not done. A head retrain should be judged by acceptance, not
by top-1 over whole conversations.

**Release build** (the pipeline's `frognano-4b-ipsupport-code` preset, the
same 8/6/4 recipe): MLX PPL 12.308 text / 3.224 code (base build 12.551 /
3.229).

**Behaviour** (`lora/eval_lora.py --backend mlx`, both 8/6/4 builds, the
agent's system prompt and tools, temperature 1.0 / top-p 0.95):

| | valid first step (75) | same tool + action as the reference | greeting tool calls (80) | of them not `done` |
|---|---|---|---|---|
| FrogNano 8/6/4 | 64 | 26 | 4 | 1 |
| + LoRA | **74** | 26 | 7 | 5 |

Valid first moves went up; the greeting reflex got slightly worse (a bare
"ок, понял" / "как дела?" sometimes starts work: `file list`, `file read`,
`run shell`). With 24 samples the first reflex run showed 0 vs 1 — noise at
that size; `EVAL_REFLEX_SAMPLES` (10 per greeting) is now the default. 6 of
the LoRA's 7 calls came on Russian messages: in the real sessions a short
Russian "ок" / "понял" mostly comes in the middle of a task, where going on
working is right. The gate failed on it; `PUBLISH=1` would have stopped
here — published by hand on the owner's call (the model serves an agent
that sends real goals, not small talk), the weakness on the card. Next
time: plain replies to bare acknowledgements outside a task in the data,
the reflex split by language.

This release ran its steps one by one on the pod (the same scripts);
`lora_pipeline.sh` as a whole hasn't run end to end yet (a quoting bug in
its train / merge / mtp steps was found in review and fixed). The gate now
also compares the same-tool rate on goals whose reference calls a tool (a
model that never calls a tool passed the old checks).

Published: `roman220220/FrogNano-4B-2609-gptq-mlx-jang-ipsupport-code-lora`
(public), adapter `roman220220/FrogNano-4B-2609-ipsupport-code-lora` (private).

## 5. Base-model notes that shape the card

- A coding agent for Microsoft's Leaf harness, not a general assistant; its
  agent benchmarks (SWE-bench Verified 61.5 % Avg@3 etc.) are Microsoft's,
  bf16, not re-run on the quantization.
- Image/video are inherited from Qwen3.5-4B, not post-trained or evaluated,
  and unsupported by Microsoft. They work as Qwen3.5-4B's do.
- License: the repo metadata says MIT, the card says Apache 2.0 (derived from
  Qwen3.5-4B, Apache 2.0). Released under Apache 2.0, which satisfies both.
- Sampling: temperature 0.6, repetition penalty 1.0, 8 192 tokens per turn,
  ~131K context.

# Ornith-1.5-35B-A3B (2026-10-06)

Base: [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B),
`qwen3_5_moe`: 40 layers (30 Gated DeltaNet + 10 gated full attention),
256 routed experts (8 active, moe_intermediate 512) plus a shared expert per
layer, untied 248 320-token embeddings, Qwen3-VL vision tower, one MTP
layer; 72 GB bf16, MIT (metadata only: the repo ships no LICENSE file).
By weights it is a fine-tune of Qwen3.6-35B-A3B: on four tensors sampled by
HTTP range requests it is 4-6x closer to Qwen3.6-35B-A3B than to
Qwen3.5-35B-A3B (layernorm relative difference 1.1 % vs 6.5 %, router
9.5 % vs 15.9 %), and identical to neither.

Released: `roman220220/Ornith-1.5-35B-A3B-gptq-mlx-jang` (8/6/6/3) and
`roman220220/Ornith-1.5-35B-A3B-gptq-mlx-jang-small` (experts' gate / up 2,
down 3).

## Results

Perplexity, 40 x 512 tokens: text = wikitext-2 test; code = the Python
standard library (`code.test.txt`, held out: the calibration's code half is
the transformers and torch sources). bf16 from HF transformers on the pod,
the builds from MLX.

| | Size | PPL text | vs bf16 | PPL code | vs bf16 |
|---|---|---|---|---|---|
| bf16 | 72 GB | 9.711 | — | 2.166 | — |
| 8/6/6/3 | 17.05 GB (3.88 bpw) | 10.368 | +6.8 % | 2.507 | +15.7 % |
| 8/6/6, experts 2/2/3 | 14.36 GB (3.27 bpw) | 11.761 | +21.1 % | 3.122 | +44.1 % |

Code loses more than prose in relative terms (its bf16 perplexity is 2.2
against 9.7): for a coding model the code column is the one to watch.
Vision: tower features vs HF at cosine 0.994 mean (0.781 min), and both
builds describe the test image correctly.

MacBook Air M5, 26 GB (8/6/6/3): 43 tok/s decoding, 788 tok/s prefill at a
2K-token prompt; peak 17.2 GB short, 18.8 GB at 2K context, i.e. at the
~19 GB default GPU limit of a 26 GB Mac.

Same code test on FrogNano-4B-2609 (MLX, same tokenizer, so absolute values
compare): bf16 3.167, our 8/6/4 3.277 (+3.5 %). The 2-bit Ornith build
(3.122) still predicts code slightly better than bf16 FrogNano.

## Exact GPTQ codes on the real model

MLX's own re-quantization of the calibrated weights would have changed
8.31 % of the packed words of the 3-bit build (4.85 % of the 2/3-bit one);
`convert_mlx.py --gptq-work` writes GPTQ's codes instead (section 0).

## Pipeline notes (A100 SXM 80 GB, 250 GB RAM, RunPod secure cloud)

- Layer-by-layer calibration with the model in CPU memory: 21.6 min per
  layer at first, all of it CPU (19 cores busy, GPU idle): every chunk's
  module inputs went to the CPU, and the experts hook gathered rows per
  expert per chunk with a device sync each. Keeping everything on the GPU
  and gathering expert rows once per layer: ~30 s per layer (capture 1 s,
  linear modules 3 s, 256 experts 15 s); the codes were identical in the
  dry run. Whole calibration ~25 min.
- Writing the exact codes with MLX's CPU backend on Linux took an hour
  (single-threaded); on the GPU stream (mlx[cuda]) minutes.
- mlx_lm.convert shards by size: a tensor's weight, scales and biases can
  land in different shards (the 2/3-bit build), so the codes are written
  with a key -> shard index over all shards.
- The runpod/pytorch torch 2.9.1 image: Ubuntu 24.04 refuses pip into the
  system Python (PEP 668): a venv on the volume with system site packages.
  The latest torchvision doesn't match torch 2.9.1 (`torchvision::nms does
  not exist`): torchvision 0.24 from the cu128 index. mlx[cuda] installs its
  own NCCL, and torch then fails to load (`undefined symbol:
  ncclCommWindowRegister`) wherever transformers imports it, which mlx_lm
  does: the MLX steps preload the NCCL next to torch.
- The network volume (MooseFS) makes pip and Python imports slow (minutes);
  big sequential reads are fine.

## GGUF: don't quantize ssm_alpha/ssm_beta (delta-rule gates)

`poc/frognano_gguf_pipeline.sh` (imatrix + JANG tensor-type recipe,
RTX 4090). First release force-quantized every `ssm_*` tensor to `Q6_K`,
including `ssm_alpha.weight` / `ssm_beta.weight` (the gated-DeltaNet's
input gates -- the GGUF-side equivalent of the MLX pipeline's
`linear_attn.in_proj_[ab]`, which `DEFAULT_KEEP_FLOAT` already knew to
leave unquantized, see above). Live user report on a Vulkan backend (old
GCN GPU): 7.4 tok/s generation vs bartowski's reference quant's 25.7
tok/s, with *normal* prompt-processing throughput -- the asymmetry
(prefill fine, decode wrecked) is the signature of a GPU/CPU graph split:
the SSM-scan op expects these gates in float, and when a backend's fused
kernel doesn't accept a quantized input it falls back to splitting the
graph and round-tripping through the CPU for that subgraph. Prefill
batches many tokens so the round-trip amortizes; decode pays it on every
single token.

Confirmed via a GGUF header dump (no download needed -- `gguf`'s
`GGUFReader` on a `Range:` HTTP fetch of the first ~20 MB covers the KV
metadata + all 441 tensor-info entries; only the tensor *data* needs the
full file):

| Tensor | Shape | What happened |
|---|---|---|
| `ssm_alpha.weight`, `ssm_beta.weight` (24 layers) | (2560, 32) | force-quantized to `Q6_K` by this pipeline's override -- the bug |
| `ssm_a`, `ssm_conv1d.weight`, `ssm_dt.bias`, `ssm_norm.weight` | small | `llama-quantize` already keeps these F32 regardless of `--tensor-type` -- the override was a harmless no-op |
| `ssm_out.weight` (24 layers) | (4096, 2560) | the real linear-attention output projection; correctly quantized, left alone |

Fix: drop `ssm_a/ssm_conv1d/ssm_dt/ssm_norm/ssm_alpha/ssm_beta` from the
`--tensor-type` overrides entirely (only `ssm_out` needs one). Cost of
leaving alpha/beta unquantized: 48 tensors x (327,680 - 67,200) bytes =
~12.5 MB, 0.36 % of the 3.48 GB file. Perplexity on the republished build
was *slightly better* (8.7031 -> 8.6972), not worse -- this tradeoff has
no downside.

## GGUF: Q8_0 is ~3x slower than Q6_K on Vulkan hardware without int8 dot

Same pipeline, after the ssm_alpha/ssm_beta fix above. Live user report on
dual AMD FirePro D700 (Tahiti, GCN1) via Vulkan: the first republish
(`Q8_0` on attention/embeddings, `Q6_K` on `ssm_out`, matching this
account's usual GGUF convention) ran at 7-9 tok/s generation, vs ~26 tok/s
for a reference `Q4_K_M` build at the same nominal quant level, with
*normal* prompt-processing throughput. Investigated live via SSH onto the
box (`roman220@10.0.0.11`, both D700s, user granted explicit access):

1. **Vulkan device capability** (`vulkaninfo`/`llama-bench`): `int dot: 0,
   matrix cores: none, fp16: 0` -- Tahiti (2012-era GCN1) has no hardware
   int8 dot-product instruction, no fp16, no tensor cores at all.
2. **`GGML_SCHED_DEBUG=2`** (needs `-v`/`--verbose` too, or the debug-level
   log lines are silently dropped) on `llama-cli --single-turn`: every
   node across 35k lines of graph-split output scheduled cleanly to
   `Vulkan0`/`Vulkan1` (one real multi-GPU split at the model's midpoint
   layer) -- no surprise CPU fallback for `GATED_DELTA_NET`/`SSM_SCAN`/
   `SSM_CONV` at all. Ruled out an op-support gap.
3. **Single-GPU `llama-bench --device Vulkan0`**: our jang build 9.19
   tok/s vs the reference `Q4_K_M` 25.97 tok/s, same box, same build --
   ruled out multi-GPU cross-device sync overhead (identical gap on one
   GPU alone).
4. **Isolated the tensor type** with `llama-quantize --allow-requantize
   --tensor-type attn_*=<type> ...` directly on the already-quantized
   file (no imatrix needed for a pure speed A/B): replacing only the
   `Q8_0` tensors (attn_q/k/v/output/gate, token_embd) --
   - `-> Q5_K`: 24.74 tok/s (recovered)
   - `-> Q6_K`: 24.97 tok/s (recovered, better quality, chosen)
   `ssm_out` was untouched in every variant (stayed `Q6_K`) -- confirms
   it was never part of the problem.

Conclusion: `Q8_0`'s Vulkan compute-shader path apparently assumes/
benefits enormously from a hardware int8 dot product; without it (common
on anything older than ~2016-era GPUs, and on several current low-power/
integrated Vulkan devices too) it falls back to a much slower generic
path. K-quants (`Q4_K`/`Q5_K`/`Q6_K`) were never built around that
instruction and don't pay the penalty. **Default recipe changed: `Q6_K`
for attention/embeddings instead of `Q8_0`, every GGUF JANG release
going forward should use a K-quant for "keep this precise", not `Q8_0`,
unless there's a specific reason to need `Q8_0`'s slightly higher
precision and the target hardware is confirmed modern enough.**

Debugging tools worth keeping: `GGML_SCHED_DEBUG=2` + `-v` for an exact
per-node backend assignment dump; `llama-quantize --allow-requantize
--tensor-type X=Y` to A/B one tensor group's type on an already-built
GGUF without re-running imatrix/conversion; `llama-bench --device
VulkanN` to isolate one GPU in a multi-GPU box; `vulkaninfo --summary`
for `int dot`/`fp16`/`matrix cores` device capability flags.

## Code perplexity (added for this model specifically)

FrogNano is a coding agent; wikitext PPL alone doesn't speak to its job.
Added a `ppl_code` step (held-out Python stdlib, no test suites -- the
same corpus `qwen35-quant/poc/make_data.py` uses for the MLX pipeline).
Results tracked about the same as wikitext: F16 2.915, this quant 2.947
(+1.10%, vs +1.15% on wikitext) -- no extra quality cost on the domain
that actually matters here.

## GGUF: Vulkan's KV-cache dequant-transpose fast path only existed for `Q8_0`

A 9-combination `-ctk`/`-ctv` sweep at 32K context (same AMD FirePro
D700 as the `Q8_0` finding above) showed K-cache quantization hurting
both speed and run-to-run stability far more than V-cache quantization,
and plain `Q4_0`/`Q4_0` losing to `Q8_0`/`Q8_0` despite being the
"simpler" type. Read `ggml_vk_flash_attn` in `ggml-vulkan.cpp`: there's
a "dequant K/V once into an f16 scratch buffer" fast path
(`use_dequant_kv`), gated on a `pipeline_dequant_transpose[type]` shader
existing for *both* K's and V's type, independently -- not on the two
types matching. That shader was registered for exactly one type:
`Q8_0`. Any KV cache touching `Q4_0` (pure or mixed with `Q8_0`) fell
back to a slower, higher-variance generic path -- explained both the
K-vs-V asymmetry (pp512 variance was large whenever only one side was
quantized) and the plain-`Q4_0` gap.

Fix: added the `Q4_0` variant of that shader (same block-layout algebra
as the existing `Q8_0` one, adapted for `Q4_0`'s nibble packing) and
registered it. No change needed in the dispatch logic -- it already
checked per-type. Verified on the same hardware: `q4_0/q4_0` 32K
context went from 82.5/13.2 tok/s (pp/tg) to 116.4/16.6, `q8_0/q4_0`
(mismatched) from 73.8±14.2/12.4 to 116.2/16.8 -- variance gone too.
Perplexity unchanged before/after (4.7455 vs 4.7392 on the same
`q4_0/q4_0` sample, within noise). Upstreamed:
[ggml-org/llama.cpp#30738](https://github.com/ggml-org/llama.cpp/pull/30738).

KV-cache size at 32K context for this model is much smaller than a
dense model's: only 8 of 32 layers are full attention (the rest are
gated-DeltaNet linear attention with fixed-size state), each layer's
K/V is GQA-reduced to 1024 elements. `f16/f16` = 1.0 GiB, `q8_0/q8_0` =
544 MiB, `q4_0/q4_0` = 288 MiB (now at full speed with the patch above).

## MTP speculative decoding: works, but not on this GPU

The published GGUF carries `blk.32.nextn.*` tensors (Qwen3.5's MTP
head) but llama.cpp logs them as "unused -- ignoring" at load. Turned
out this GGUF predates upstream's `_QwenMtpMixin` (the HF config's
`mtp_num_hidden_layers: 1` wasn't being read into the GGUF's
`qwen35.nextn_predict_layers` key at conversion time). Re-converting
with current `convert_hf_to_gguf.py` sets that key correctly, and
`convert_hf_to_gguf.py --mtp` exports the head as a standalone draft
GGUF for classic two-model speculative decoding
(`llama-speculative-simple -m target.gguf -md mtp-draft.gguf --spec-type
draft-mtp`) -- no llama.cpp code changes needed, this infra already
exists upstream (`src/models/qwen35.cpp`'s `build_mtp`).

The head itself is good: 85-93% accept rate on code continuations.
But on the same D700/GCN1 box, speculative decoding still came out
**~2x slower** than plain generation (best tuned case 12.3 tok/s vs
24.4 tok/s plain, `Q4_K_M`-quantized draft). Each draft+verify round
is an extra GPU dispatch round-trip, and dispatch latency -- not
compute -- is already this GPU's bottleneck (see the `Q8_0` finding
above). Tuned `--spec-draft-n-max` (8 beat the default 3 and beat 16)
and `--poll 100`/`--poll-draft 100` each independently recovered about
+30% over naive defaults (9.45 -> ~12.2-12.3 tok/s), but combining them
didn't stack, and neither closed the 2x gap -- that would need changing
how llama.cpp batches/pipelines the draft and verify dispatches, not a
parameter.

Checked and ruled out as explanations for the plain-generation "sawtooth"
GPU utilization pattern (`nvtop` showing clean 0%/100% square waves on
single-stream decode): `--poll` level (0/50/100, no difference, plain
generation isn't host-wait-bound the way draft+verify round-trips are)
and the `amdgpu` `power_dpm_force_performance_level` governor (`auto`
vs `high`, no difference -- the card already reaches boost clocks under
the bursty load). The sawtooth is just what batch=1 autoregressive
decode looks like when per-token GPU work is small relative to Vulkan
dispatch overhead; nothing to fix at the config level.

Conclusion: ship the MTP draft GGUF, document the tradeoff honestly
(worth trying on modern NVIDIA/AMD RDNA where dispatch is cheap, net
loss on old GCN-class Vulkan hardware), don't claim a universal win.

## GGUF vision: re-checked an old "can't do this" conclusion, found it stale

The first release of this card said the `QWEN35` GGUF architecture
can't carry a vision tower at all -- true when written. Re-checked
upstream `llama.cpp`'s `conversion/__init__.py` architecture-to-module
maps (while investigating something unrelated) and found
`"Qwen3_5ForConditionalGeneration": "qwen3vl"` already registered in
the mmproj-model map -- the same pattern as the MTP metadata gap found
earlier this project: a feature landed upstream after this account's
last conversion, and the old "not supported" conclusion was never
revisited.

`convert_hf_to_gguf.py --mmproj` against the original HF checkpoint
exported a clean 672 MB F16 mmproj (298 tensors, standard
`clip.cpp`/`mtmd` naming: `v.blk.*`, `v.patch_embd`,
`v.position_embd`, `mm.0`/`mm.2` projector) with zero code changes
needed -- the conversion-side architecture mapping and the C++ runtime
(`tools/mtmd`) were both already in place. Verified working end to end
with `llama-mtmd-cli` on real test hardware (the same AMD D700 used
throughout this project): correctly described a real photo (breed,
pose, fur/eye/nose detail, floor material) with no quantization applied
to the vision tower.

**Lesson for next time**: an old "X isn't supported" conclusion in a
card is a snapshot of upstream at the time it was written, not a fact
about the architecture -- re-check it against current `llama.cpp`
before repeating it, the same way a stale metadata/feature gap should
be re-checked rather than assumed permanent.

**Follow-up: the test D700 only has ~5.75 GiB of real VRAM per GPU**
(`vulkaninfo`'s `memoryHeaps`: a `DEVICE_LOCAL`-flagged heap of 5.75
GiB, plus a second, much bigger 30.25 GiB heap with no
`DEVICE_LOCAL` flag -- a host-memory-backed fallback Vulkan can
silently spill into over PCIe when a model doesn't fit, with no error,
just a large and easy-to-misattribute slowdown). This retroactively
explains the very first MTP speculative-decoding number in this
project (2.01 tok/s, F16 target model, 8.65 GB -- doesn't fit in 5.75
GiB): most of that model was almost certainly being fetched over PCIe
on every forward pass, not demonstrating "F16 is just slow" the way it
was first described. The later, valid comparison (`Q6_K` target,
3.06 GB, genuinely fits) still stands -- speculative decoding is still
a net loss on this card -- but that first F16 data point should be
read as "didn't fit in VRAM," not as a clean measurement.

Given that little real headroom, re-tested whether `Q8_0`'s known
decode-path penalty on this hardware (see above) also applies to the
vision tower, instead of assuming it does and leaving the mmproj at
F16 "to be safe": it doesn't. `Q8_0` mmproj (347 MB) encoded the same
test image *faster* than F16 (672 MB) -- 2.94s vs 4.43s -- with no
observed quality difference. Image encoding is one large batched
forward pass, much closer to prompt processing than to the
many-small-sequential-matmuls decode pattern that `Q8_0` struggles
with on this GPU. Published `Q8_0` only; the F16 upload was removed
after this result rather than kept as a redundant "safer" option that
turned out not to be safer, just bigger.

# Qwen4-35B-A3B (qwen4_moe, 2026-12-06)

Qwen's 35B MoE (256 routed experts, 8 active, ~3B per token) with hyper-connections (4 streams
of 2048), a per-layer n-gram embedding (PLE, in layer 1, 41 GB of tables in bf16), sparse
(QSA-indexed) full attention every 4th layer, Gated DeltaNet in the rest, a vision encoder
and an MTP layer. bf16 is 114 GB: experts 64.4 GB, n-gram tables 41.0 GB, everything else 8 GB.
No audio tower.

## MLX (GPTQ JANG 8/6/6/4, `VARIANT=qwen4-35b`)

| | Size | PPL text | vs bf16 | PPL code | vs bf16 |
|---|---|---|---|---|---|
| bf16 (HF transformers 5.26, offloaded) | 114 GB | 9.036 | — | 2.408 | — |
| GPTQ JANG 8/6/6/4, tables 4-bit RTN | 33.4 GB | 9.130 | +1.0 % | 2.450 | +1.8 % |

Recipe keys: attn (q/k/v/o + `self_attn.indexer.index_qk_proj`) 8, linear 6, shared 6, ple
(`ple.key_proj`, `ple.value_proj`) 8, experts 4. Hyper-connection mixers stay bf16
(`hyper_connection` in the default keep-float list); the n-gram tables are lookups, RTN at
`--table-bits 4`. 17.7 % of the packed words would differ under MLX's re-quantization (exact
codes written). Calibration 128 x 512 tokens: each layer reached 249-256 of 256 experts,
median ~1000-1900 rows per expert, min 1 (an expert with almost no rows gets close to RTN).
~50 s a layer on the A100, 34 min for 40 layers.

What the port needed (all in the scripts, not special cases):
- Per-chunk layer inputs: the PLE reads each chunk's token ids (`ple_input_ids` kwarg), and the
  first layer's input is the embeddings repeated over the hc streams, so `_Catch` now records
  the first hidden state and kwargs per chunk instead of assuming `embed_tokens(ids)`.
- The router may mark a slot unused with index `num_experts`; those are skipped.
- MLX paths: decoder layers at `model.layers.N` (Qwen3.5: `language_model.model.layers.N`),
  found in the converted tree, not hardcoded.
- Pod deps: `tiktoken` (Qwen4's tokenizer ships as a tiktoken file); `USE_HUB_KERNELS=NO`
  (transformers 5.26 otherwise fetches `kernels-community/activation` and refuses it without a
  trust decision); `hf_reference.py` lets an offloaded `lm_head` (weight on `meta`) move its
  own input.
- Qwen ships the chat format as Python (`encoding_qwen4.py`), no Jinja template:
  `templates/qwen4-chat_template.jinja` is the one llama.cpp's converter embeds (the same text
  as mlx-community's `chat_template.jinja`), copied into the MLX build.
- The MTP layer was left out of the first MLX upload (the fork's qwen4_exp dropped `mtp.*`);
  added the same day, below.

### The MTP head (GPTQ 8-bit, added 2026-12-06)

Qwen4's head (llama.cpp `qwen4exp` `graph_mtp`): one RMS over the backbone's 4 x 2048
hyper-connection streams before the final mixer (`pre_fc_norm_hidden`, 8192 wide),
`fc_hidden` per stream + `fc_embedding` of the next token (llama.cpp concatenates them as
`eh_proj`), one full-attention QSA layer without PLE (hyper-connections, 256 experts), its own
mixer (`mtp.hyper_connection_mixer`), the shared `lm_head`. `pre_fc_norm_*` are zero-centered in
the checkpoint (raw mean -0.34 / -0.86): folded `1 + w` like the other norms. transformers 5.26
has no MTP code (`_keys_to_ignore_on_load_unexpected = ["^mtp.*"]`) and names the QSA layers
`indexed_attention`.

Fork: ipsupport-llc/mlx-lm#71 (MTP class, `backbone` / `mtp_step` / `rollback_speculative_cache`;
rejected drafts roll back the deltanet, PLE and image-position states from what the verify
forward put in `ssm_sink`; `_kv_room` no longer assumes an `offset` on the cache).

Calibration without redoing the layers: the pod with the bf16 layers was gone, so
`qwen4_mtp_head.py hidden` ran the published MLX build over the 128 calibration chunks
(`backbone()`: the streams before the mixer, the head's input), and `gptq_qwen35.py --head-only`
calibrated only the head on them (it loads the text model up to the first full-attention
layer for the layer kwargs). 256/256 experts hit, median 1450 rows. ~1 min on the A100.

| Head | Size | first draft accepted, wikitext | code |
|---|---|---|---|
| bf16 | 1.72 GB | 0.654 | 0.829 |
| RTN 8-bit | 0.92 GB | 0.656 | 0.829 |
| **GPTQ 8-bit (shipped)** | **0.92 GB** | **0.656** | **0.829** |

At 8 bits the three are the same (GPTQ's codes differ from RTN in 52 % of the packed words, the
drafts don't). Speed on the A100 with mlx[cuda], generation only, 256 tokens, median of 2:

| tok/s | code | prose | reasoning |
|---|---|---|---|
| plain | 21.3 | 21.2 | 20.7 |
| 1 draft | 28.2 | 24.7 | 28.0 |
| 2 drafts | 30.3 | 26.3 | 33.3 |
| 3 drafts | 24.9 | 23.4 | 29.5 |
| adaptive (<= 3) | 28.5 | 26.9 | 30.9 |

Per step: decode 44 ms (MLX's CUDA backend is overhead-bound here), verify 2 / 3 tokens 59 / 64
ms, head 1.7 ms; the sink and rollback are not measurable. Greedy MTP output equals plain
decoding up to the first near-tie (token 47 of the check prompt: ' pairs' -1.125 vs ' (' -1.25,
one bf16 step at logits ~20); every head splits at the same token. A Mac is not measured.

### Vision: an 8-bit patch embedding broke the fork's tower

8-bit vision tower like Ornith: features at cosine **0.53** against HF; the same tower in
bf16 (sanitized from the snapshot) 0.994. Cause: `VisionModel.__call__` cast the pixels to
`patch_embed.proj.weight.dtype`, uint32 once quantized. Fix here: `patch_embed.proj` stays bf16
(with `pos_embed`), the rest 8-bit: cosine **0.992**, correct image answer. Fixed in the fork
too (ipsupport-llc/mlx-lm#70, bcb039c: cast to the bias dtype).

### Pod sizing

114 GB bf16 must fit CPU memory: the first A100 SXM pod had 117 GB RAM (deleted); US-MD-1 gave
250 GB. Volume 600 GB (snapshot 114, GPTQ layers ~110, assembled checkpoint 114, MLX 33).
HF reference with `device_map=auto` (76 GiB GPU, rest CPU): ~8 min for both perplexities and
the vision features.

## GGUF (`poc/qwen4_gguf_pipeline.sh`, on the DGX Spark)

Run inside `ghcr.io/ggml-org/llama.cpp:full-cuda` (b13024; needs `transformers>=5.26` and
`tiktoken` installed for the converter, and `USER`/`LOGNAME` set when the container runs as a
uid without a passwd entry). imatrix on a Q8_0 (bf16 needs ~73 GB resident), 400 x 512 tokens of
calibration_datav3 + site-packages Python.

| | Size | PPL text | vs Q8_0 | PPL code | vs Q8_0 |
|---|---|---|---|---|---|
| Q8_0 | 59.1 GB | 6.446 | — | 2.367 | — |
| jang (experts gate/up Q4_K, down Q5_K) | 34.3 GB | 6.439 | ±0 % | 2.425 | +2.5 % |
| small (gate/up IQ3_S, down Q4_K) | 30.1 GB | 6.693 | +3.8 % | 2.481 | +4.8 % |

`llama-perplexity` numbers (40 x 512, first chunks) are not comparable with the MLX check's
(spread chunks, HF reference). Common types: `attn_` Q8_0 (this also catches the linear
attention's fused `attn_qkv_gate`), `ssm_out` and shexp Q6_K, `hc_`, `ssm_beta_alpha`,
`ple_conv1d` bf16, `ple_` Q8_0, tables IQ4_NL (11.5 GB); the QSA indexer stays bf16.

Speed on the GB10 with the MTP sidecar (Q8_0): 77 tok/s (jang), 79 (small), ~63 % of drafts
accepted, on llama.cpp built for sm_121. The same jang on the prebuilt ghcr full-cuda image:
14 tok/s. Code, a tool call and an image question checked through llama-server.
