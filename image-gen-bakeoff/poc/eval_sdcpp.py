"""GGUF builds against bf16, both through stable-diffusion.cpp's sd-cli (the
runtime the Intel Arc B50 will use), same prompts and seeds:

  - one PNG per prompt per build (seed fixed);
  - wall time and peak GPU memory of the sd-cli process (nvidia-smi polled);
  - each build's images against the bf16 build's: PSNR, SSIM and LPIPS.

    python eval_sdcpp.py --sd /workspace/sdcpp/build/bin/sd-cli --config builds.json \\
        --prompts prompts.json --out /workspace/gguf-eval [--only flux3_klein] [--n 12]

builds.json: {"<model>": {"common": [...sd-cli args...], "builds": {"bf16": [...], "q8_0": [...]}}}
The first build of each model is the reference.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path


def peak_gpu_mb(proc: subprocess.Popen, out: list) -> None:
    peak = 0
    while proc.poll() is None:
        try:
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout
            for line in q.splitlines():
                pid, mb = [x.strip() for x in line.split(",")]
                if int(pid) == proc.pid:
                    peak = max(peak, int(mb))
        except Exception:
            pass
        time.sleep(0.25)
    out.append(peak)


def run(sd: str, args: list, log: Path) -> tuple[float, int, int]:
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen([sd, *args], stdout=f, stderr=subprocess.STDOUT)
        peak: list = []
        th = threading.Thread(target=peak_gpu_mb, args=(p, peak))
        th.start()
        p.wait()
        th.join()
    return time.time() - t0, peak[0] if peak else 0, p.returncode


def metrics(ref: Path, img: Path, lpips_fn) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    a = np.asarray(Image.open(ref).convert("RGB"))
    b = np.asarray(Image.open(img).convert("RGB"))
    r = {"psnr": float(peak_signal_noise_ratio(a, b)),
         "ssim": float(structural_similarity(a, b, channel_axis=2))}
    ta = torch.from_numpy(a).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
    tb = torch.from_numpy(b).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
    with torch.no_grad():
        r["lpips"] = float(lpips_fn(ta, tb).item())
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--metrics-only", action="store_true")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    all_prompts = json.load(open(args.prompts))["images"]
    prompts = all_prompts[: args.n]
    out = Path(args.out)
    res_path = out / "results.json"
    results = json.load(open(res_path)) if res_path.exists() else {}
    for model, mc in cfg.items():
        if args.metrics_only or (args.only and model not in args.only.split(",")):
            continue
        for build, bargs in mc["builds"].items():
            d = out / model / build
            d.mkdir(parents=True, exist_ok=True)
            r = results.setdefault(model, {}).setdefault(build, {"runs": {}})
            for p in prompts:
                png = d / f"{p['id']}.png"
                if png.exists():
                    continue
                dt, peak, rc = run(args.sd, [*mc["common"], *bargs, "-p", p["text"], "-s", str(args.seed),
                                             "-o", str(png)], d / f"{p['id']}.log")
                r["runs"][p["id"]] = {"sec": round(dt, 1), "peak_mb": peak, "rc": rc}
                json.dump(results, open(res_path, "w"), indent=1)
                print(f"{model} {build} {p['id']} rc={rc} {dt:.0f}s peak={peak}MB", flush=True)
    # quality against each model's reference build, on every prompt both builds have
    # (models are run with different --n)
    import lpips
    fn = lpips.LPIPS(net="alex").cuda()
    for model, mc in cfg.items():
        if model not in results:
            continue
        builds = list(mc["builds"])
        ref = builds[0]
        for build in builds[1:]:
            if build not in results[model]:
                continue
            q = {}
            for p in all_prompts:
                a, b = out / model / ref / f"{p['id']}.png", out / model / build / f"{p['id']}.png"
                if a.exists() and b.exists():
                    q[p["id"]] = metrics(a, b, fn)
            results[model][build]["vs_" + ref] = q
            if q:
                results[model][build]["mean_vs_" + ref] = {k: sum(v[k] for v in q.values()) / len(q)
                                                           for k in ("psnr", "ssim", "lpips")}
                print(model, build, json.dumps(results[model][build]["mean_vs_" + ref]), flush=True)
    json.dump(results, open(res_path, "w"), indent=1)
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
