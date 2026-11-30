"""Text-to-image graphs for ComfyUI (the bake-off settings: each model with its
authors' sampling, bf16 weights, no prompt upsampler). Every graph ends in a
SaveImage node called "save"."""

from __future__ import annotations


def _save(g: dict, image: list, prefix: str) -> dict:
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": image, "filename_prefix": prefix}}
    return g


def flux3(text: str, seed: int, w: int, h: int, prefix: str, base: bool = False) -> dict:
    """FLUX.3 Image Klein: distilled 16 steps CFG 1, base 50 steps CFG 3.5."""
    unet = "flux3-image-klein-base-bf16.safetensors" if base else "flux3-image-klein-bf16.safetensors"
    steps, cfg = (50, 3.5) if base else (16, 1.0)
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_bf16.safetensors", "type": "flux3",
                                                        "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": ""}},
        "lat": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "ks": {"class_type": "KSampler", "inputs": {"model": ["unet", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                                                    "latent_image": ["lat", 0], "seed": seed, "steps": steps, "cfg": cfg,
                                                    "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
    }
    return _save(g, ["dec", 0], prefix)


def zimage(text: str, seed: int, w: int, h: int, prefix: str) -> dict:
    """Z-Image Turbo: 8 steps, CFG 1, res_multistep, shift 3."""
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors",
                                                        "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2",
                                                        "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "ms": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["unet", 0], "shift": 3.0}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}},
        "neg": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}},
        "lat": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "ks": {"class_type": "KSampler", "inputs": {"model": ["ms", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                                                    "latent_image": ["lat", 0], "seed": seed, "steps": 8, "cfg": 1.0,
                                                    "sampler_name": "res_multistep", "scheduler": "simple",
                                                    "denoise": 1.0}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
    }
    return _save(g, ["dec", 0], prefix)


def ming(text: str, seed: int, w: int, h: int, prefix: str) -> dict:
    """Ming-Image-0.2-Design: 12 steps, CFG 1 (BasicGuider), euler, flux shift."""
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "ming_image_0.2_design_bf16.safetensors",
                                                        "weight_dtype": "default"}},
        "ms": {"class_type": "ModelSamplingFlux", "inputs": {"model": ["unet", 0], "max_shift": 1.15, "base_shift": 0.5,
                                                             "width": w, "height": h}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors", "type": "qwen_image",
            "device": "default"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "ming_image_vae_bf16.safetensors"}},
        "lat": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "sched": {"class_type": "BasicScheduler", "inputs": {"model": ["ms", 0], "scheduler": "simple", "steps": 12,
                                                             "denoise": 1.0}},
        "samp": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "guide": {"class_type": "BasicGuider", "inputs": {"model": ["ms", 0], "conditioning": ["pos", 0]}},
        "sca": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guide", 0],
                                                                  "sampler": ["samp", 0], "sigmas": ["sched", 0],
                                                                  "latent_image": ["lat", 0]}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["sca", 0], "vae": ["vae", 0]}},
    }
    return _save(g, ["dec", 0], prefix)


# name -> (builder, default size)
MODELS = {
    "flux3-klein": (lambda t, s, w, h, p: flux3(t, s, w, h, p), "1920x1088"),
    "flux3-klein-base": (lambda t, s, w, h, p: flux3(t, s, w, h, p, base=True), "1920x1088"),
    "z-image-turbo": (zimage, "1920x1088"),
    "ming-image-0.2": (ming, "2560x1440"),
}
IMAGE_SIZES = {"1920x1088", "1088x1920", "1024x1024", "1536x1024", "1024x1536", "1536x864", "864x1536",
               "2560x1440", "1440x2560", "2048x2048"}
