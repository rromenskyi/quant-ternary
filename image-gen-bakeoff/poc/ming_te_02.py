"""Ming-Image 0.2 text encoder in bf16, in ComfyUI's single-file layout (the one
stable-diffusion.cpp reads): ComfyUI's 0.1 bf16 file with the connector and
mlp tensors replaced by 0.2's. The Ling-mini-2.0 weights (mllm/) are
byte-identical between inclusionAI's 0.1 and 0.2 repos (same LFS hashes);
only connector/ and mlp/ changed. Those are fp32 at inclusionAI; ComfyUI
stores them as bf16, and so does this file. The 0.1 sources are checked equal to
ComfyUI's tensors first, so the name mapping is proven, not assumed.

    python ming_te_02.py --comfy01 ming_image_0.1_ling_mini_2.0_bf16.safetensors \
        --v01 Ming-Image-0.1-Design --v02 Ming-Image-0.2-Design --out ming_image_0.2_ling_mini_2.0_bf16.safetensors
"""

import argparse
import glob

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def comfy_name(part: str, k: str) -> str | None:
    if part == "connector":
        if k.startswith("model.layers."):
            return "connector." + k[len("model."):]
        if k == "model.norm.weight":
            return "connector.norm.weight"
        return None  # the connector's own embed_tokens: not in ComfyUI's file
    return "query_tokens" if k == "query_tokens_dict.16x16" else k


def sources(root: str) -> dict:
    out = {}
    for part in ("connector", "mlp"):
        for f in sorted(glob.glob(f"{root}/{part}/*.safetensors")):
            s = safe_open(f, "pt")
            for k in s.keys():
                n = comfy_name(part, k)
                if n:
                    out[n] = (f, k)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy01", required=True)
    ap.add_argument("--v01", required=True)
    ap.add_argument("--v02", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = safe_open(a.comfy01, "pt")
    meta = c.metadata()
    s01, s02 = sources(a.v01), sources(a.v02)
    assert set(s01) == set(s02), "0.1 and 0.2 parts differ in names"
    missing = [n for n in s01 if n not in c.keys()]
    assert not missing, f"not in ComfyUI's file: {missing[:5]}"
    for n, (f, k) in s01.items():
        ref = c.get_tensor(n)  # the sources are fp32, ComfyUI cast them to bf16
        assert torch.equal(ref, safe_open(f, "pt").get_tensor(k).to(ref.dtype)), f"0.1 source != ComfyUI for {n}"
    print(f"{len(s01)} connector/mlp tensors: 0.1 sources equal ComfyUI's; replacing with 0.2", flush=True)
    out, changed = {}, 0
    for n in c.keys():
        if n in s02:
            f, k = s02[n]
            ref = c.get_tensor(n)
            t = safe_open(f, "pt").get_tensor(k).to(ref.dtype)
            assert t.shape == ref.shape and t.dtype == ref.dtype, n
            changed += int(not torch.equal(t, ref))
            out[n] = t
        else:
            out[n] = c.get_tensor(n)
    save_file(out, a.out, metadata=meta)
    print(f"MING_TE_DONE {a.out}: {len(out)} tensors, {changed} changed from 0.1", flush=True)


if __name__ == "__main__":
    main()
