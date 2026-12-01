"""Text-to-image bake-off: every prompt x seed through every model variant,
via ComfyUI's API on the pod (each model with its authors' sampling settings,
at its own native 16:9 size; no prompt upsampler for any model).

    python run_images.py --prompts prompts.json --out /workspace/bakeoff/images \\
        [--variants ming02,flux3_base] [--seeds 1,2] [--server http://127.0.0.1:18188]

Outputs <out>/<variant>/<prompt id>_s<seed>.png and <out>/timings.json.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def ming02(text: str, seed: int) -> dict:
    """Ming-Image-0.2-Design: 12 steps, CFG 1 (BasicGuider), euler, flux shift
    (the 0.1 template's graph with the 0.2 weights; settings from the 0.2 card)."""
    w, h = 2560, 1440
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ming_image_0.2_design_bf16.safetensors",
                                                     "weight_dtype": "default"}},
        "3": {"class_type": "ModelSamplingFlux", "inputs": {"model": ["1", 0], "max_shift": 1.15, "base_shift": 0.5,
                                                            "width": w, "height": h}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors",
                                                     "type": "qwen_image", "device": "default"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": text}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": "ming_image_vae_bf16.safetensors"}},
        "7": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "BasicScheduler", "inputs": {"model": ["3", 0], "scheduler": "simple", "steps": 12,
                                                         "denoise": 1.0}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "11": {"class_type": "BasicGuider", "inputs": {"model": ["3", 0], "conditioning": ["5", 0]}},
        "12": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["11", 0],
                                                                 "sampler": ["9", 0], "sigmas": ["8", 0],
                                                                 "latent_image": ["7", 0]}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["6", 0]}},
    }


def _flux3(unet: str, steps: int, cfg: float, text: str, seed: int) -> dict:
    w, h = 1920, 1088
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_bf16.safetensors", "type": "flux3",
                                                     "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": text}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
                                                   "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg,
                                                   "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
    }


def flux3_base(text: str, seed: int) -> dict:
    """FLUX.3 Image Klein base: 50 steps, CFG 3.5 (template defaults)."""
    return _flux3("flux3-image-klein-base-bf16.safetensors", 50, 3.5, text, seed)


def flux3_distilled(text: str, seed: int) -> dict:
    """FLUX.3 Image Klein (distilled): 16 steps, CFG 1."""
    return _flux3("flux3-image-klein-bf16.safetensors", 16, 1.0, text, seed)


def hidream_o1(text: str, seed: int) -> dict:
    """HiDream-O1-Image (full): 40 steps, CFG 5, dpmpp_2m_sde_gpu, noise scale 8,
    patch-seam smoothing (template defaults)."""
    w, h = 2560, 1440
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "hidream_o1_image_bf16.safetensors"}},
        "2": {"class_type": "ModelNoiseScale", "inputs": {"model": ["1", 0], "noise_scale": 8.0}},
        "3": {"class_type": "HiDreamO1PatchSeamSmoothing", "inputs": {"model": ["2", 0], "start_percent": 0.8,
                                                                      "end_percent": 1.0, "pattern": "single_shift",
                                                                      "passes": "ramp_2_4", "blend": "median",
                                                                      "strength": 1.0}},
        "4": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "normal", "steps": 40,
                                                         "denoise": 1.0}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": text}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": ""}},
        "7": {"class_type": "EmptyHiDreamO1LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "dpmpp_2m_sde_gpu"}},
        "9": {"class_type": "SamplerCustom", "inputs": {"model": ["3", 0], "add_noise": True, "noise_seed": seed,
                                                        "cfg": 5.0, "positive": ["5", 0], "negative": ["6", 0],
                                                        "sampler": ["8", 0], "sigmas": ["4", 0],
                                                        "latent_image": ["7", 0]}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
    }


def zimage_turbo(text: str, seed: int) -> dict:
    """Z-Image Turbo: 8 steps, CFG 1, res_multistep, shift 3 (template defaults)."""
    w, h = 1920, 1088
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors",
                                                     "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2",
                                                     "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": text}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
                                                   "latent_image": ["7", 0], "seed": seed, "steps": 8, "cfg": 1.0,
                                                   "sampler_name": "res_multistep", "scheduler": "simple",
                                                   "denoise": 1.0}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
    }


VARIANTS = {f.__name__: f for f in (ming02, flux3_base, flux3_distilled, hidream_o1, zimage_turbo)}


def call(server: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(server + path, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def run(server: str, graph: dict, prefix: str) -> tuple[str, float]:
    graph = dict(graph)
    graph["14"] = {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": prefix}}
    t0 = time.time()
    pid = call(server, "/prompt", {"prompt": graph})["prompt_id"]
    while True:
        h = call(server, f"/history/{pid}")
        if pid in h:
            st = h[pid]["status"]
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st.get("messages"))[:2000])
            imgs = h[pid]["outputs"]["14"]["images"]
            return imgs[0]["filename"] if not imgs[0].get("subfolder") else imgs[0]["subfolder"] + "/" + imgs[0][
                "filename"], time.time() - t0
        time.sleep(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--comfy-output", default="/workspace/runpod-slim/ComfyUI/output")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--server", default="http://127.0.0.1:18188")
    args = ap.parse_args()
    prompts = json.load(open(args.prompts))["images"]
    out = Path(args.out)
    timings_path = out / "timings.json"
    timings = json.load(open(timings_path)) if timings_path.exists() else {}
    # one model at a time: ComfyUI keeps the last model loaded
    for v in args.variants.split(","):
        (out / v).mkdir(parents=True, exist_ok=True)
        for seed in map(int, args.seeds.split(",")):
            for p in prompts:
                dst = out / v / f"{p['id']}_s{seed}.png"
                if dst.exists():
                    continue
                name, dt = run(args.server, VARIANTS[v](p["text"], seed), f"bakeoff/{v}/{p['id']}_s{seed}")
                Path(args.comfy_output, name).rename(dst)
                timings[f"{v}/{dst.name}"] = round(dt, 1)
                json.dump(timings, open(timings_path, "w"), indent=1)
                print(f"{v} {dst.name} {dt:.1f}s", flush=True)
    print("IMAGES_DONE", flush=True)


if __name__ == "__main__":
    main()
