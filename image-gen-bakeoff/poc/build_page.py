"""Blind-test files for the vote page: every generated still resized to
1600x900 JPEG and every video copied, under random names, one round per
prompt x seed, candidates shuffled per round. Writes <out>/rounds.json (what
the page shows) and <out>/../mapping.json (which file is which model: kept
out of the published page).

    python build_page.py --prompts prompts.json --images images --videos videos --out page
"""

from __future__ import annotations

import argparse
import json
import random
import secrets
import shutil
from pathlib import Path

from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    prompts = json.load(open(args.prompts))
    out = Path(args.out)
    (out / "f").mkdir(parents=True, exist_ok=True)
    mapping_path = out.parent / "mapping.json"
    mapping = json.load(open(mapping_path)) if mapping_path.exists() else {}  # source path -> published name
    rounds = []

    def publish(src: Path, ext: str) -> str:
        key = str(src)
        if key not in mapping:
            mapping[key] = f"f/{secrets.token_hex(6)}{ext}"
            if ext == ".jpg":
                Image.open(src).convert("RGB").resize((1600, 900), Image.LANCZOS).save(out / mapping[key], quality=88)
            else:
                shutil.copy(src, out / mapping[key])
        return mapping[key]

    for kind, root, ext, items in (("image", Path(args.images), ".png", prompts["images"]),
                                   ("video", Path(args.videos), ".mp4", prompts["videos"])):
        variants = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []
        seeds = sorted({f.stem.rsplit("_s", 1)[1] for v in variants for f in (root / v).glob("*" + ext)})
        for seed in seeds:
            for p in items:
                files = [root / v / f"{p['id']}_s{seed}{ext}" for v in variants]
                files = [f for f in files if f.exists()]
                if len(files) < 2:
                    continue
                rng.shuffle(files)
                year, _, name = p["id"].partition("-")
                rounds.append({
                    "id": f"{kind}-{p['id']}-s{seed}",
                    "kind": kind,
                    "title": f"{year} · {name.replace('-', ' ')}" + (f" · take {seed}" if len(seeds) > 1 else ""),
                    "short": f"{year[2:]}{'v' if kind == 'video' else ''}{'·' + seed if len(seeds) > 1 else ''}",
                    "prompt": p["text"],
                    "items": [{"f": publish(f, ".jpg" if kind == "image" else ".mp4")} for f in files],
                })
    json.dump(rounds, open(out / "rounds.json", "w"), indent=1)
    json.dump(mapping, open(mapping_path, "w"), indent=1)
    print(f"PAGE_DONE {len(rounds)} rounds, {sum(len(r['items']) for r in rounds)} files")


if __name__ == "__main__":
    main()
