"""Image graphs for ComfyUI (the bake-off settings: each model with its authors'
sampling, bf16 weights, no prompt upsampler). Every graph ends in a SaveImage
node called "save". FLUX.3 Klein also edits: given reference images (names in
ComfyUI's input folder) it follows the prompt as an instruction on them, and
so does Ming."""

from __future__ import annotations


def _save(g: dict, image: list, prefix: str) -> dict:
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": image, "filename_prefix": prefix}}
    return g


def flux3(text: str, seed: int, w: int | None, h: int | None, prefix: str, base: bool = False,
          refs: tuple[str, ...] = (), ref_mp: float = 1.0) -> dict:
    """FLUX.3 Image Klein: distilled 16 steps CFG 1, base 50 steps CFG 3.5.

    With refs (ComfyUI's stock edit graph without its prompt upsampler) the
    images are scaled to ref_mp megapixels, VAE-encoded and appended to both
    conditionings; with no size the output takes the first image's shape."""
    unet = "flux3-image-klein-base-bf16.safetensors" if base else "flux3-image-klein-bf16.safetensors"
    steps, cfg = (50, 3.5) if base else (16, 1.0)
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_bf16.safetensors", "type": "flux3",
                                                        "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": ""}},
        "lat": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w or 1024, "height": h or 1024,
                                                                  "batch_size": 1}},
        "ks": {"class_type": "KSampler", "inputs": {"model": ["unet", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                                                    "latent_image": ["lat", 0], "seed": seed, "steps": steps, "cfg": cfg,
                                                    "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
    }
    if refs:
        ref = {"positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0],
               "resolution": "resize", "resolution.megapixels": ref_mp}
        for i, name in enumerate(refs):
            g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            ref[f"images.image{i}"] = [f"img{i}", 0]
        g["ref"] = {"class_type": "ReferenceMultiLatent", "inputs": ref}
        g["ks"]["inputs"].update(positive=["ref", 0], negative=["ref", 1])
        if not w:
            del g["lat"]
            g["ks"]["inputs"]["latent_image"] = ["ref", 2]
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


def ming(text: str, seed: int, w: int | None, h: int | None, prefix: str,
         refs: tuple[str, ...] = (), ref_mp: float = 1.0) -> dict:
    """Ming-Image-0.2-Design: 12 steps, CFG 1 (BasicGuider), euler, flux shift.

    With refs the first image is scaled to ref_mp megapixels (sides a multiple
    of 16) and the output takes its size; the text encoder sees every image and
    the sampler gets them as clean frames (TextEncodeMingImageEdit)."""
    if refs:
        w, h = ["sz", 0], ["sz", 1]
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
    if refs:
        enc = {"clip": ["clip", 0], "prompt": text, "vae": ["vae", 0]}
        for i, name in enumerate(refs):
            g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            enc[f"images.image_{i + 1}"] = [f"img{i}", 0]
        g["sc"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["img0", 0], "upscale_method": "lanczos",
                                                                      "megapixels": ref_mp, "resolution_steps": 16}}
        g["sz"] = {"class_type": "GetImageSize", "inputs": {"image": ["sc", 0]}}
        enc["images.image_1"] = ["sc", 0]
        g["pos"] = {"class_type": "TextEncodeMingImageEdit", "inputs": enc}
    return _save(g, ["dec", 0], prefix)


# name -> (builder, default size, can edit). Builders take
# (text, seed, w, h, prefix, **edit) where edit is {"refs", "ref_mp"} or empty.
MODELS = {
    "flux3-klein": (flux3, "1920x1088", True),
    "flux3-klein-base": (lambda *a, **k: flux3(*a, base=True, **k), "1920x1088", True),
    "z-image-turbo": (zimage, "1920x1088", False),
    "ming-image-0.2": (ming, "2560x1440", True),
}
IMAGE_SIZES = {"1920x1088", "1088x1920", "1024x1024", "1536x1024", "1024x1536", "1536x864", "864x1536",
               "2560x1440", "1440x2560", "2048x2048"}
