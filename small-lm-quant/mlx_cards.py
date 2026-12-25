"""MLX model cards from mlx_results.json (written from the kl_mlx.py logs).  python mlx_cards.py [NAME ...]"""
import json
import sys

from gguf_cards import H, M, STACK

R = json.loads((H / "mlx_results.json").read_text())
T = {
 "MiniCPM5-2B": ("KL 1.4e-6", "Weak spots, as in BF16: rewriting a message politely, and Russian.",
   {"65": " One of five facts came out wrong, which BF16 and the larger build got right."}),
 "granite-4.2-3b": ("mean KL 6e-5, nearly all of it from one token", "\n**Thinking can be very long, in BF16 too.** Asked eight times to find a one-line bug, with a limit of 8,000\ntokens, BF16 took 769 to 7,853 tokens, the 8/6-bit build ran into the limit twice and the 6/5-bit build\nnever; every finished answer was right. Set a token limit.\n\n",
   {"65": " One small logic puzzle came out\nwrong, and on one prompt it was still thinking at 12,000 tokens."}),
 "Nanbeige4.3-3B": ("KL 3e-5", "Thinking can be long: thousands of tokens on some prompts.", {"86": ""}),
}
F = {"86": ("", 8, 6, 8, 8), "65": ("-small", 6, 5, 4, 6)}
TEXT = {"wiki.test.raw": "wikitext", "code.test.txt": "code", "multi.test.txt": "six languages"}
pc = lambda a, b: "0.0 %" if abs(a / b - 1) < 5e-4 else f"{(a / b - 1) * 100:+.1f} %"
for n in sys.argv[1:] or [n for n in M if n in R]:
    m = M[n]
    for v, (suf, at, ml, em, hd) in F.items():
        if v not in R[n]:
            continue
        r = R[n][v]; o = "65" if v == "86" else "86"; repo = f"{n}-gptq-mlx-jang{suf}"
        rows = "\n".join(f"| {TEXT[t]} | {b:.3f} | {p:.3f} ({pc(p, b)}) | {k:.4f} | {s:.1f} % |" for t, (k, s, p, b) in r["kl"].items())
        rtn = R[n]["rtn"]
        other = "" if o not in R[n] else f"{'Smaller' if v == '86' else 'Larger, closer to the original'}, {R[n][o]['size'] / 1e9:.1f} GB: [{n}-gptq-mlx-jang{F[o][0]}](https://huggingface.co/roman220220/{n}-gptq-mlx-jang{F[o][0]})."
        noise = "\nCompare the KL rather than perplexity: this model's perplexity moves by 1–2 % from numerics alone.\n" if n.startswith("Nan") else ""
        card = f"""---
license: apache-2.0
license_link: LICENSE
base_model: {m['base']}
pipeline_tag: text-generation
library_name: mlx
language: {m['lang']}
tags:
""" + "".join(f"  - {t}\n" for t in ["mlx", "quantized", *m["tags"], "tool-use", "gptq", "jang"]) + f"""---

# {m['title']} — MLX, GPTQ JANG, {r['size'] / 1e9:.1f} GB

{m['intro']}
The BF16 weights are {m['bf']:.1f} GB.

## Measured

Against the BF16 model in the same MLX code, 20 × 512 tokens each of wikitext-2
test, Python standard library code, and WMT24++ in Russian, Chinese, German,
Spanish, French and Japanese:

| Text | PPL, BF16 | PPL, this build | KL | Same top token |
|---|---|---|---|---|
{rows}
{noise}
{other}{' ' if other else ''}GGUF: [{n}-GGUF-jang-imatrix](https://huggingface.co/roman220220/{n}-GGUF-jang-imatrix).

mlx-lm was checked against the Transformers code on the BF16 weights, 4096 tokens in
fp32: {T[n][0]}.

The build answered the same 18 prompts as the BF16 model, thinking on, one run each: code,
arithmetic, SQL, JSON, a summary, five facts, a log to diagnose and tool calls.{T[n][2].get(v, '')}
{T[n][1]}{'' if T[n][1].endswith(chr(10)) else ' '}This is a quick check, not a benchmark. Speed on a Mac is not measured yet.

## Usage

Works with released mlx-lm (checked with 0.32.2, tool calls included).

```bash
pip install -U mlx-lm
mlx_lm.server --model roman220220/{repo} --temp {m['temp']} --top-p 0.95 --top-k 40 --min-p 0.05
```

`--top-k` and `--min-p` are llama.cpp's defaults, which mlx-lm leaves off. Without them stray
words and symbols can slip in, mostly in languages the model is weak in. To turn thinking off, send `"chat_template_kwargs": {{"enable_thinking": false}}` with the request.

## How it was made

GPTQ at {at} bits for attention and {ml} for the MLP, group size 64. The embedding is {em}-bit
and the output matrix {hd}-bit, both with plain rounding. Scales and biases are rounded to BF16, as
MLX stores them, before the codes are chosen, so GPTQ corrects for that rounding too.
Plain rounding at 6 bits for attention and 4 for the MLP is far worse on this model: KL {rtn[0]:.2f} / {rtn[1]:.2f} / {rtn[2]:.2f}.

Calibration: 384 × 512 tokens, a quarter wikitext-2, a quarter Python code, half human-written
prompts and answers ([Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset)) in English,
Russian, Chinese, Japanese and five European languages, in the model's chat format. Pipeline:
[quant-ternary](https://github.com/rromenskyi/quant-ternary).

{STACK}## License

**Apache 2.0**, the same license as the base model; see [`LICENSE`](LICENSE).

Modified from [{m['base']}](https://huggingface.co/{m['base']}):
weights quantized and converted to MLX as described above.
"""
        (H / "cards" / f"{repo}.md").write_text(card)
