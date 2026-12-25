"""GGUF model cards from gguf_results.json (written from the llama-perplexity logs).  python gguf_cards.py"""
import json
from pathlib import Path

H = Path(__file__).parent
R = json.loads((H / "gguf_results.json").read_text())
STACK = (H.parent / "aion-quant/cards/Aion-1.0-Instruct-2.3B-GGUF-jang-imatrix.md").read_text()
STACK = STACK[STACK.index("## The IPSupport local-AI stack"):STACK.index("## License")]
M = {
 "MiniCPM5-2B": dict(base="openbmb/MiniCPM5-2B", title="MiniCPM5 2B", lang="[en, zh]", tags=["minicpm5"], bf=5.04,
  intro="OpenBMB's [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) is a small text model with\noptional thinking and tool calls, 128K tokens of context.",
  builds=["Q8_0", "Q6_K-jang", "Q5_K-jang", "Q4_K-jang", "Q4_K-small"], default="Q5_K-jang", temp="1.0",
  which="`Q5_K-jang`. It fits a 3 GB budget with the full 32K context and is clearly closer\nto the original than the 4-bit files.",
  mem=[("Q5_K-jang", "32K", "2.63 GB", "2.97 GB"), ("Q4_K-jang", "32K", "2.50 GB", "2.84 GB")],
  tried="""`Q5_K-jang`, `Q4_K-jang` and `Q4_K-small` each got the same 18 prompts as the BF16 model, thinking
on, one run each. In English, code, arithmetic, JSON, a summary, five facts and the tool calls came out right. Weak
spots: rewriting a message politely, and SQL details (`Q5_K-jang` cut off the last day of the
year, `Q4_K-small` wrote SQLite syntax when asked for PostgreSQL).

**Languages:** English and Chinese are the model's own. Russian is poor already in BF16, and the
quantized files sometimes drop Chinese or English words into it. With thinking off the model
is much weaker; leave it on.""", note=""),
 "granite-4.2-3b": dict(base="ibm-granite/granite-4.2-3b", title="Granite 4.2 3B", lang="[en, de, es, fr, ja, pt, ar, cs, it, ko, nl, zh]", tags=["granite", "granite-4.2"], bf=7.32,
  intro="IBM's [Granite 4.2 3B](https://huggingface.co/ibm-granite/granite-4.2-3b) is a small text model with\noptional thinking and tool calls, 12 tested languages, 128K tokens of context.",
  builds=["Q8_0", "Q6_K-jang", "Q5_K-jang", "Q4_K-jang", "Q4_K-small"], default="Q5_K-jang", temp="1.0",
  which="`Q5_K-jang` is a good default. `Q4_K-small` fits a 3 GB budget with 8K of context, or\nabout 4 GB with 32K.",
  mem=[("Q4_K-small", "8K", "2.49 GB", "2.67 GB"), ("Q4_K-small", "32K", "3.60 GB", "3.81 GB")],
  tried="""`Q4_K-small` got the same 18 prompts as the BF16 model, thinking on, one run each: code, arithmetic,
SQL, JSON, a summary, five facts, a log to diagnose and tool calls. It answered all of them
usefully. Thinking can be long: a small logic puzzle took 5,800 tokens, most of an 8K context.

**Languages:** Russian isn't on IBM's list, but the answers in it were readable and mostly correct.""", note=""),
 "Nanbeige4.3-3B": dict(base="Nanbeige/Nanbeige4.3-3B", title="Nanbeige4.3 3B", lang="[en, zh]", tags=["nanbeige", "looped-transformer", "agent"], bf=8.34,
  intro="[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is a small agentic text model with\noptional thinking and tool calls. It runs its 22 layers twice per token.",
  builds=["Q8_0", "Q6_K-jang", "Q5_K-jang", "Q4_K-jang"], default="Q5_K-jang", temp="0.6",
  which="`Q5_K-jang`. `Q4_K-jang` saves only 0.18 GB, and its KL is 1.6 to 2.3 times higher.",
  mem=[("Q5_K-jang", "32K", "6.43 GB", "7.04 GB"), ("Q4_K-jang", "32K", "6.25 GB", "6.86 GB"), ("Q4_K-jang", "8K", "3.78 GB", "4.36 GB")],
  tried="""`Q5_K-jang` and `Q4_K-jang` each got the same 18 prompts as the BF16 model, thinking on, one run each:
code, arithmetic, SQL, JSON, a summary, five facts, a log to diagnose and tool calls. `Q5_K-jang`
answered all of them usefully; `Q4_K-jang` got one logic puzzle wrong. Thinking can be long: up to 5,900 tokens.""",
  note="""
**Read the KL column, not perplexity.** This model's perplexity moves by 1–2 % from
numerics alone: BF16 against itself, with flash attention off, gives +1.8 % / +0.8 % / +2.0 %
at KL 0.003 / 0.008 / 0.003. The KL of the files below is well above that, so the difference is real.
It is also larger than for most models at the same bits, probably because every layer's error counts twice.

**The cache is large for a 3B model**, because each of the two passes keeps its own.
"""),
}
pc = lambda r: "0.0 %" if abs(r - 1) < 5e-4 else f"{(r - 1) * 100:+.1f} %"
S3 = ("wiki", "code", "multi")
for n, m in M.items():
    r = R[n]; rows = []
    for b in m["builds"]:
        g = r["gguf"][b]
        rows.append(f"| `{b}` | {r['size'][f'{n}-{b}.gguf'] / 1e9:.2f} GB | " + " / ".join(pc(g[s][0]) for s in S3) + " | " + " / ".join(f"{g[s][1]:.3f}" for s in S3) + " |")
    small = " `Q4_K-small` has the embedding at\nQ4_K, the output matrix at Q6_K and attention at Q5_K." if "Q4_K-small" in m["builds"] else ""
    card = f"""---
license: apache-2.0
license_link: LICENSE
base_model: {m['base']}
pipeline_tag: text-generation
language: {m['lang']}
tags:
""" + "".join(f"  - {t}\n" for t in ["gguf", "llama.cpp", *m["tags"], "tool-use", "jang", "imatrix", "quantized"]) + f"""---

# {m['title']} — GGUF, JANG + imatrix

{m['intro']}
{m['note']}
| File | Size | PPL change, text / code / languages | KL, text / code / languages |
|---|---|---|---|
""" + "\n".join(rows) + f"""

Against the BF16 GGUF ({m['bf']:.2f} GB), `llama-perplexity --kl-divergence`, 20 × 1024
tokens each of wikitext-2 test, Python standard library code, and WMT24++ in
Russian, Chinese, German, Spanish, French and Japanese.

**Which one:** {m['which']}

## Memory

Buffers llama-server allocates with every layer on the GPU and an 8-bit KV cache:

| File | Context | GPU | GPU and CPU together |
|---|---|---|---|
""" + "\n".join(f"| `{a}` | {b} | {c} | {d} |" for a, b, c, d in m["mem"]) + f"""

The GPU driver needs some memory on top.

## Tried

{m['tried']}

This is a quick check, not a benchmark; the authors' scores are for the original weights.

## Usage

Checked with llama.cpp b13642.

```bash
llama-server -m {n}-{m['default']}.gguf -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 --jinja --temp {m['temp']} --top-p 0.95
```

`--jinja` turns on the model's own chat template, which tool calls need. To turn thinking off,
send `"chat_template_kwargs": {{"enable_thinking": false}}` with the request.

## How it was made

The `jang` files keep attention, the embedding and the output matrix at Q8_0, and
lower only the MLP; in `Q4_K-jang` the MLP's `ffn_down` stays at Q5_K.{small} The importance matrix is included
(`imatrix-{n}.gguf`) for your own builds.

It was computed on the BF16 model over text: a quarter wikitext-2, a quarter Python code, half
human-written prompts and answers ([Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset))
in English, Russian, Chinese, Japanese and five European languages, in the model's chat format. Pipeline:
[quant-ternary](https://github.com/rromenskyi/quant-ternary).

{STACK}## License

**Apache 2.0**, the same license as the base model; see [`LICENSE`](LICENSE).

Modified from [{m['base']}](https://huggingface.co/{m['base']}):
weights converted to GGUF and quantized as described above.
"""
    (H / "cards" / f"{n}-GGUF-jang-imatrix.md").write_text(card)
