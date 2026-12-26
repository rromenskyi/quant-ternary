"""Calibration and held-out text for small chat models with a ChatML template.
calib: WikiText-2, code, and Aya's human-written prompts/answers as chats in ten languages; eval: WMT24++ in six."""
import json, os, pathlib, random, sysconfig
import transformers
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
D = "/q/data/"; os.makedirs(D, exist_ok=True)
langs = {"English", "German", "Spanish", "Portuguese", "Italian", "French", "Simplified Chinese", "Traditional Chinese", "Chinese", "Japanese", "Russian"}
files = [f for f in HfApi().list_repo_files("CohereLabs/aya_dataset", repo_type="dataset") if f.startswith("data/train") and f.endswith(".parquet")]
by = {}
for f in files:
    t = pq.read_table(hf_hub_download("CohereLabs/aya_dataset", f, repo_type="dataset"), columns=["inputs", "targets", "language"]).to_pylist()
    for r in t:
        if r["language"] in langs and len(r["targets"]) > 80: by.setdefault(r["language"], []).append(r)
print({k: len(v) for k, v in by.items()})
random.seed(0); chat = []
for l, rs in by.items():
    random.shuffle(rs); n = 0
    for r in rs:
        chat.append(f"<|im_start|>user\n{r['inputs']}<|im_end|>\n<|im_start|>assistant\n{r['targets']}<|im_end|>\n"); n += len(chat[-1].encode())
        if n > 90_000: break
random.shuffle(chat); multi = "".join(c for c in chat)
def wikitext(split):
    return "".join(pq.read_table(hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset"))["text"].to_pylist())
def sources(root, skip=()):
    fs = [p for p in sorted(pathlib.Path(root).rglob("*.py")) if not set(skip) & set(p.parts)]
    return "\n\n".join(t for t in (p.read_text(encoding="utf-8", errors="ignore") for p in fs) if len(t) > 2000)
open(D + "wiki.test.raw", "w").write(wikitext("test"))
# held-out code: the standard library; calibration code: Transformers' sources
open(D + "code.test.txt", "w").write(sources(sysconfig.get_paths()["stdlib"], ("test", "tests", "idlelib", "site-packages", "dist-packages")))
w, c = wikitext("train")[:320_000], sources(transformers.__path__[0])
c = c[len(c) // 3:][:320_000]
out, i = [], 0
while i < len(w): out += [w[i:i+4096], c[i:i+4096]]; i += 4096
wc = "".join(out); k = 4096; o = []
for i in range(0, max(len(wc), len(multi)), k): o += [wc[i:i+k], multi[i:i+k]]
open(D + "calib-mixed.txt", "w").write("".join(o)); print("calib chars", len(wc), len(multi))
ev = []
fs = HfApi().list_repo_files("google/wmt24pp", repo_type="dataset")
for p in ("ru_RU", "zh_CN", "de_DE", "es_MX", "fr_FR", "ja_JP"):
    f = [x for x in fs if p in x][0]
    rows = [json.loads(l) for l in open(hf_hub_download("google/wmt24pp", f, repo_type="dataset"))]
    ev.append([r["target"] for r in rows if not r.get("is_bad_source")])
# languages take turns in blocks of ~1500 characters
its, o = ["\n".join(e) for e in ev], []
for i in range(0, 60_000, 1500): o += [t[i:i+1500] + "\n\n" for t in its]
open(D + "multi.test.txt", "w").write("".join(o)); print("eval chars", sum(map(len, o))); print("DATA_DONE")
