"""Text-to-video bake-off through ComfyUI's API on the pod: each video prompt x
seed through LTX-2.5 (22B distilled, video + audio, two-stage: half size then
the x2 latent upscaler) and Wan 2.2 14B (high/low-noise experts, 20 steps,
CFG 3.5), 1280x720, 5 s; settings from ComfyUI's templates, prompt
enhancers off.

    python run_videos.py --prompts prompts.json --out /workspace/bakeoff/videos [--variants ltx25,wan22]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from run_images import call

W, H, SECONDS = 1280, 720, 5

WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
                "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，"
                "背景人很多，倒着走，裸露，NSFW")


def ltx25(text: str, seed: int) -> dict:
    fps = 24
    n = SECONDS * fps + 1
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
                                                        "weight_dtype": "default"}},
        "vvae": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
                                                        "type": "ltxv", "device": "default"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0],
                                                           "text": "pc game, console game, video game, cartoon, childish, ugly"}},
        "cond": {"class_type": "LTXVConditioning", "inputs": {"positive": ["pos", 0], "negative": ["neg", 0],
                                                              "frame_rate": float(fps)}},
        "vlat": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": W // 2, "height": H // 2, "length": n,
                                                                  "batch_size": 1}},
        "alat": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": n, "frame_rate": fps,
                                                                  "batch_size": 1, "audio_vae": ["avae", 0]}},
        "av1": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["vlat", 0], "audio_latent": ["alat", 0]}},
        "noise1": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "samp1": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "sig1": {"class_type": "ManualSigmas", "inputs": {
            "sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"}},
        "guide1": {"class_type": "LTXVDualCFGGuider", "inputs": {"model": ["unet", 0], "positive": ["cond", 0],
                                                                 "negative": ["cond", 1], "video_cfg": 1.0,
                                                                 "audio_cfg": 1.0}},
        "s1": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise1", 0], "guider": ["guide1", 0],
                                                                 "sampler": ["samp1", 0], "sigmas": ["sig1", 0],
                                                                 "latent_image": ["av1", 0]}},
        "sep1": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["s1", 0]}},
        "upm": {"class_type": "LatentUpscaleModelLoader", "inputs": {
            "model_name": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"}},
        "up": {"class_type": "LTXVLatentUpsampler", "inputs": {"samples": ["sep1", 0], "upscale_model": ["upm", 0],
                                                               "vae": ["vvae", 0]}},
        "av2": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["up", 0], "audio_latent": ["sep1", 1]}},
        "noise2": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
        "sig2": {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.85, 0.7250, 0.4219, 0.0"}},
        "s2": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise2", 0], "guider": ["guide1", 0],
                                                                 "sampler": ["samp1", 0], "sigmas": ["sig2", 0],
                                                                 "latent_image": ["av2", 0]}},
        "sep2": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["s2", 0]}},
        "vdec": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["sep2", 0], "vae": ["vvae", 0], "tile_size": 512,
                                                            "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}},
        "adec": {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["sep2", 1], "audio_vae": ["avae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["vdec", 0], "audio": ["adec", 0],
                                                          "fps": float(fps)}},
    }
    return g


def wan22(text: str, seed: int) -> dict:
    fps = 16
    n = SECONDS * fps + 1
    steps, switch, cfg = 20, 10, 3.5
    return {
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                                                        "type": "wan", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "hi": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
                                                      "weight_dtype": "default"}},
        "lo": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
                                                      "weight_dtype": "default"}},
        "hi_s": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["hi", 0], "shift": 5.0}},
        "lo_s": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["lo", 0], "shift": 5.0}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": WAN_NEGATIVE}},
        "lat": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": W, "height": H, "length": n,
                                                                    "batch_size": 1}},
        "k1": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["hi_s", 0], "add_noise": "enable", "noise_seed": seed, "steps": steps, "cfg": cfg,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["pos", 0], "negative": ["neg", 0],
            "latent_image": ["lat", 0], "start_at_step": 0, "end_at_step": switch,
            "return_with_leftover_noise": "enable"}},
        "k2": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["lo_s", 0], "add_noise": "disable", "noise_seed": 0, "steps": steps, "cfg": cfg,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["pos", 0], "negative": ["neg", 0],
            "latent_image": ["k1", 0], "start_at_step": switch, "end_at_step": steps,
            "return_with_leftover_noise": "disable"}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["k2", 0], "vae": ["vae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["dec", 0], "fps": float(fps)}},
    }


VARIANTS = {f.__name__: f for f in (ltx25, wan22)}


def run(server: str, graph: dict, prefix: str) -> tuple[str, float]:
    graph = dict(graph)
    graph["save"] = {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": prefix,
                                                           "format": "auto", "format.codec": "auto"}}
    t0 = time.time()
    pid = call(server, "/prompt", {"prompt": graph})["prompt_id"]
    while True:
        h = call(server, f"/history/{pid}")
        if pid in h:
            st = h[pid]["status"]
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st.get("messages"))[:2000])
            out = h[pid]["outputs"]["save"]
            item = (out.get("images") or out.get("videos") or out.get("gifs"))[0]
            return (item["subfolder"] + "/" if item.get("subfolder") else "") + item["filename"], time.time() - t0
        time.sleep(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--comfy-output", default="/workspace/runpod-slim/ComfyUI/output")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--server", default="http://127.0.0.1:18188")
    args = ap.parse_args()
    prompts = json.load(open(args.prompts))["videos"]
    out = Path(args.out)
    timings_path = out / "timings.json"
    timings = json.load(open(timings_path)) if timings_path.exists() else {}
    for v in args.variants.split(","):
        (out / v).mkdir(parents=True, exist_ok=True)
        for seed in map(int, args.seeds.split(",")):
            for p in prompts:
                dst = out / v / f"{p['id']}_s{seed}.mp4"
                if dst.exists():
                    continue
                name, dt = run(args.server, VARIANTS[v](p["text"], seed), f"bakeoff/{v}/{p['id']}_s{seed}")
                Path(args.comfy_output, name).rename(dst)
                timings[f"{v}/{dst.name}"] = round(dt, 1)
                json.dump(timings, open(timings_path, "w"), indent=1)
                print(f"{v} {dst.name} {dt:.1f}s", flush=True)
    print("VIDEOS_DONE", flush=True)


if __name__ == "__main__":
    main()
