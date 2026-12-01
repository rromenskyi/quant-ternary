"""LTX-2.5 text/image-to-video as a ComfyUI API graph: ComfyUI's
video_ltx2_5_t2v / _i2v templates (22B distilled, two stages: half size, then
the x2 latent upscaler and a short refine), bf16 weights, prompt enhancer off."""

from __future__ import annotations

FPS = 24
NEGATIVE = "pc game, console game, video game, cartoon, childish, ugly"
STAGE1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
STAGE2 = "0.85, 0.7250, 0.4219, 0.0"


def build(text: str, seed: int, seconds: int, width: int, height: int, prefix: str,
          image: str | None = None, negative: str = NEGATIVE) -> dict:
    """`image`: a file name already uploaded to ComfyUI's input folder (i2v)."""
    n = seconds * FPS + 1
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "ltx-2.5-22b-distilled-transformer-bf16.safetensors", "weight_dtype": "default"}},
        "vvae": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-video-vae-bf16.safetensors"}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": "ltx-2.5-audio-vae-bf16.safetensors"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", "type": "ltxv", "device": "default"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": negative}},
        "cond": {"class_type": "LTXVConditioning", "inputs": {
            "positive": ["pos", 0], "negative": ["neg", 0], "frame_rate": float(FPS)}},
        "vlat": {"class_type": "EmptyLTXVLatentVideo", "inputs": {
            "width": width // 2, "height": height // 2, "length": n, "batch_size": 1}},
        "alat": {"class_type": "LTXVEmptyLatentAudio", "inputs": {
            "frames_number": n, "frame_rate": FPS, "batch_size": 1, "audio_vae": ["avae", 0]}},
        "noise1": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "samp": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "sig1": {"class_type": "ManualSigmas", "inputs": {"sigmas": STAGE1}},
        "guide": {"class_type": "LTXVDualCFGGuider", "inputs": {
            "model": ["unet", 0], "positive": ["cond", 0], "negative": ["cond", 1], "video_cfg": 1.0, "audio_cfg": 1.0}},
        "upm": {"class_type": "LatentUpscaleModelLoader", "inputs": {
            "model_name": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"}},
        "noise2": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
        "sig2": {"class_type": "ManualSigmas", "inputs": {"sigmas": STAGE2}},
    }
    video1 = ["vlat", 0]
    if image:
        g["img"] = {"class_type": "LoadImage", "inputs": {"image": image}}
        g["resize"] = {"class_type": "ResizeImageMaskNode", "inputs": {
            "input": ["img", 0], "resize_type": "scale longer dimension", "resize_type.longer_size": 1536,
            "scale_method": "lanczos"}}
        g["prep"] = {"class_type": "LTXVPreprocess", "inputs": {"image": ["resize", 0], "img_compression": 18}}
        g["i2v1"] = {"class_type": "LTXVImgToVideoInplace", "inputs": {
            "vae": ["vvae", 0], "image": ["prep", 0], "latent": ["vlat", 0], "strength": 0.7, "bypass": False}}
        video1 = ["i2v1", 0]
    g["av1"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": video1, "audio_latent": ["alat", 0]}}
    g["s1"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise1", 0], "guider": ["guide", 0], "sampler": ["samp", 0], "sigmas": ["sig1", 0],
        "latent_image": ["av1", 0]}}
    g["sep1"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["s1", 0]}}
    g["up"] = {"class_type": "LTXVLatentUpsampler", "inputs": {
        "samples": ["sep1", 0], "upscale_model": ["upm", 0], "vae": ["vvae", 0]}}
    video2 = ["up", 0]
    if image:
        g["i2v2"] = {"class_type": "LTXVImgToVideoInplace", "inputs": {
            "vae": ["vvae", 0], "image": ["prep", 0], "latent": ["up", 0], "strength": 1.0, "bypass": False}}
        video2 = ["i2v2", 0]
    g["av2"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": video2, "audio_latent": ["sep1", 1]}}
    g["s2"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise2", 0], "guider": ["guide", 0], "sampler": ["samp", 0], "sigmas": ["sig2", 0],
        "latent_image": ["av2", 0]}}
    g["sep2"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["s2", 0]}}
    g["vdec"] = {"class_type": "VAEDecodeTiled", "inputs": {
        "samples": ["sep2", 0], "vae": ["vvae", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64,
        "temporal_overlap": 16}}
    g["adec"] = {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["sep2", 1], "audio_vae": ["avae", 0]}}
    g["video"] = {"class_type": "CreateVideo", "inputs": {"images": ["vdec", 0], "audio": ["adec", 0], "fps": float(FPS)}}
    g["save"] = {"class_type": "SaveVideo", "inputs": {
        "video": ["video", 0], "filename_prefix": prefix, "format": "auto", "format.codec": "auto"}}
    return g
