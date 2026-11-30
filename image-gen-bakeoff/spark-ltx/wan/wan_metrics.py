"""Wan GGUF clips against the fp16 clips (wan_eval.sh output): every 4th
frame, PSNR / SSIM / LPIPS (AlexNet); per build the mean over clips and
frames, plus a contact sheet of each clip's middle frame per build.

    python wan_metrics.py /w/wan-eval/t2v
"""

import json
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

E = Path(sys.argv[1])
order = ["fp16", "fp16-te_q8_0", "q8_0", "q6_K", "q5_K", "q4_K", "q3_K", "q4_K-te_q4_K"]
builds = [b for b in order if (E / b).is_dir()]
clips = sorted(p.stem for p in (E / "fp16").glob("clip*.npy"))
fn = lpips.LPIPS(net="alex").cuda()
res, sheet_rows = {}, []
for clip in clips:
    ref = np.load(E / "fp16" / f"{clip}.npy")
    row = []
    for b in builds:
        f = E / b / f"{clip}.npy"
        if not f.exists():
            continue
        v = np.load(f)
        row.append((b, v[v.shape[0] // 2]))
        if b == "fp16":
            continue
        for i in range(0, ref.shape[0], 4):
            a, c = ref[i], v[i]
            ta = torch.from_numpy(a).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
            tc = torch.from_numpy(c).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
            with torch.no_grad():
                l = float(fn(ta, tc).item())
            r = res.setdefault(b, {"psnr": [], "ssim": [], "lpips": []})
            r["psnr"].append(float(peak_signal_noise_ratio(a, c)))
            r["ssim"].append(float(structural_similarity(a, c, channel_axis=2)))
            r["lpips"].append(l)
    sheet_rows.append(row)
out = {b: {k: float(np.mean(v)) for k, v in r.items()} | {"frames": len(r["lpips"])} for b, r in res.items()}
json.dump(out, open(E / "metrics.json", "w"), indent=1)
for b, m in out.items():
    print(b, {k: round(v, 4) for k, v in m.items()})
W, H = 416, 240
cols = max(len(r) for r in sheet_rows)
sheet = Image.new("RGB", (W * cols, H * len(sheet_rows)))
for y, row in enumerate(sheet_rows):
    for x, (b, frame) in enumerate(row):
        im = Image.fromarray(frame).resize((W, H))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 130, 16), fill=(0, 0, 0))
        d.text((4, 2), b, fill=(255, 255, 0))
        sheet.paste(im, (x * W, y * H))
sheet.save(E / "sheet.jpg", quality=85)
print("METRICS_DONE")
