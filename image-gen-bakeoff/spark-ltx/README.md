# Image and video models on the DGX Spark, behind a token API

Everything lives in `~/comfy-ltx` on the Spark (host user, no system changes);
two containers:

- `comfy-ltx` — ComfyUI 0.46 in `nvcr.io/nvidia/pytorch:26.10-py3` (arm64,
  GB10), venv in `~/comfy-ltx/venv` reusing the image's torch, models in
  `~/comfy-ltx/models`: LTX-2.5 22B distilled bf16 (Gemma 4 12B encoder bf16,
  video/audio VAEs, x2 latent upscaler) and, for images, FLUX.3 Image Klein
  distilled + base (Qwen3-VL-4B, FLUX.2 VAE), Z-Image Turbo (Qwen3-4B, FLUX.1
  VAE), Ming-Image 0.2 Design (ComfyUI's int8 Ling encoder), all bf16;
  `--base-directory /w`. 90 GB memory limit. Listens on 127.0.0.1:8188 only.
- `ltx-api` — `api/app.py` (FastAPI) on port 8190 inside the Docker network
  only; `spark-caddy` publishes it as `https://spark.ipsupport.biz:8190`. It
  also serves a web page at `/` (`api/ui/index.html`: image and video forms,
  a gallery of jobs tagged `web` with queue state, "animate" to use a result
  as the first frame, "edit" to use it as the photo to edit, "again" for a new
  seed; the gallery updates cards in place, so a playing or fullscreen video
  is not interrupted by the polling; asks for a token
  once and keeps it in the browser).
  Bearer tokens, one per line so a user's token can be revoked alone, from
`~/comfy-ltx/api/state/token` (600). Jobs are async:

```
POST   /v1/videos               {"prompt", "seconds" 1-10, "seed"?, "size"?, "negative_prompt"?, "image"?: base64}
GET    /v1/videos/{id}          queued | running | completed | failed (+ queue_position)
GET    /v1/videos/{id}/content  video/mp4
DELETE /v1/videos/{id}
POST   /v1/images               {"prompt", "model"?, "size"?, "seed"?, "image"?: base64, "megapixels"? 0.25-2}
GET    /v1/images/{id}, /v1/images/{id}/content (image/png), DELETE /v1/images/{id}
POST   /v1/images/{id}/again, /v1/videos/{id}/again   same settings and photo/first frame, new seed
GET    /healthz                 no token
```

Image models (`api/image_graphs.py`, the bake-off settings): `flux3-klein`
(default, ~22 s at 1920x1088, ~31 s after a model switch), `flux3-klein-base`
(~128-142 s), `z-image-turbo` (15-22 s), `ming-image-0.2` (2560x1440, 46-55 s).

Editing: with `image` the prompt is an instruction for that photo ("add a thick
mustache"). FLUX.3 Klein (both) and Ming do it, Z-Image cannot (422). The
photo is scaled to `megapixels` (default 1) and the result keeps its shape, so
`size` is refused with `image`; an explicit size with another aspect shifted
the framing and weakened the edit in our test. Klein uses ComfyUI's stock edit
graph (`ReferenceMultiLatent`) without its Qwen3.5 prompt upsampler, Ming
`TextEncodeMingImageEdit`. Measured on a 1000x1333 portrait: Klein 22-33 s at
1 MP (880x1168 out), 50 s at 2 MP; Klein base 117 s; Ming 43-54 s. English
instructions work best: "приделай ему густые усы" also added a beard. The
uploaded photo sits in ComfyUI's input folder as `api_<id>.png` until the job
is deleted.

Sizes: 1280x704 (default), 960x544, 768x448, 704x1280, 544x960. `image`
makes it image-to-video (first frame). At most 8 jobs waiting.

Speed on the GB10 (bf16): 94-122 s per 5 s clip at 1280x704; through the API,
4 s 960x544 text-to-video 52 s, 4 s 1280x704 image-to-video 100 s; the longest
allowed job, 10 s 1280x704 text-to-video, 174 s. Free memory stayed above 42 GB
(10 s jobs) and 64 GB (5 s jobs) of 121.

Start (all use `--restart unless-stopped`; only Caddy publishes ports):

```sh
docker network create ltx-net
docker run -d --name comfy-ltx --restart unless-stopped --user $(id -u):$(id -g) \
  -e HOME=/w/home -e USER=$(id -un) -e LOGNAME=$(id -un) --network ltx-net \
  --gpus all --ipc=host --memory=90g --memory-swap=90g -p 127.0.0.1:8188:8188 \
  -v ~/comfy-ltx:/w nvcr.io/nvidia/pytorch:26.10-py3 bash /w/start.sh
docker run -d --name ltx-api --restart unless-stopped --user $(id -u):$(id -g) \
  -e HOME=/app --network ltx-net -v ~/comfy-ltx/api:/app \
  -v ~/comfy-ltx/api/state:/state -v ~/comfy-ltx/output/api:/out/api -v ~/comfy-ltx/input:/in python:3.12-slim bash /app/start_api.sh
# LLMs: llama-server in router mode (container llm, the image's own llama-server, no third-party
# proxy). Presets in llm/models.ini (~/llm-gemma/models.ini): Gemma 4 26B-A4B (ggml-org GGUF: Q8_0,
# BF16 mmproj, Q8_0 MTP draft; llm/dl.sh), Qwen3.8-Flash-Next (ISTA-DASLab GSQ-RCO IQ3_S,
# ~/llm-gemma/dl-qwen.sh) and Nemotron 3.5 Bolt 74B-A9B 24GB (NVIDIA GGUF, IQ2_XXS experts with
# QAD, DFlash/LiLiCorr drafter; ~/llm-gemma/dl-bolt.sh) and Qwen4-35B-A3B (ggml-org Q8_0 + MTP
# sidecar; ~/llm-gemma/dl-qwen4.sh). One model resident at a time
# (--models-max 1), loaded by the first request that names it, unloaded after 5 min without
# requests; --offline: names outside the presets never download. Token in ~/llm-gemma/state/token.
# Image: llama.cpp built from upstream source for sm_121 (llm/build-llama-sm121.sh <tag>; now b13016,
# the first release with qwen4_moe; the b12939 image is kept for a rollback).
# The ghcr.io server-cuda image has no NVFP4 MMQ kernels for the GB10 and Bolt crashes on it
# ("quantize_mmq_nvfp4 has no device code compatible"); NVIDIA's card asks for an sm_121 build.
docker run -d --name llm --restart unless-stopped --gpus all --user $(id -u):$(id -g) \
  --memory=80g --memory-swap=80g --network ltx-net -v ~/llm-gemma/models:/models:ro \
  -v ~/llm-gemma/models.ini:/cfg/models.ini:ro -v ~/llm-gemma/state/token:/run/token:ro \
  local/llama.cpp:server-cuda-sm121-b13016 --models-preset /cfg/models.ini --models-max 1 \
  --sleep-idle-seconds 300 --offline --api-key-file /run/token --no-webui --host 0.0.0.0 --port 8080
# Measured 2026-12-03 on the new image: Bolt 75 tok/s with thinking (DFlash acceptance 0.49,
# mean 4.4 tokens), 88-100 tok/s short answers, tool calls OK; Gemma 85 tok/s, Qwen 31 tok/s.
# Bolt with 2 slots (256K each): two requests at once 56 + 45 tok/s, 90 tok/s in total.
# Qwen4 (b13016, 2 x 128K): 66-69 tok/s, MTP acceptance 0.60, tool calls OK; 85 of 121 GB in use.
# KV cache q8_0 for all presets (2026-12-05): Qwen4 85 -> 79 GB in use, speeds unchanged
# (Gemma 86, Qwen3.8 32, Bolt 102 short, Qwen4 73 tok/s).
# Then contexts raised: Gemma 4 x 64K (55 GB in use), Qwen4 2 x 256K (86 GB in use).
# Rollback: the same command with ghcr.io/ggml-org/llama.cpp:server-cuda (Bolt then fails).
# (the old single-model container gemma-26b is stopped with restart=no, kept for a rollback)
# TLS front (proxy/: Caddy + Cloudflare DNS plugin, Let's Encrypt via DNS-01);
# ~/spark-proxy/cf.env holds CF_API_TOKEN (Zone DNS Edit + Zone Read, one zone), mode 600
docker build -t spark-caddy:2.10-cf ~/spark-proxy
docker run -d --name spark-caddy --restart unless-stopped --user $(id -u):$(id -g) --memory=512m \
  --network ltx-net -p 0.0.0.0:8190:8190 -p 0.0.0.0:8191:8191 --env-file ~/spark-proxy/cf.env \
  -e XDG_DATA_HOME=/data -e XDG_CONFIG_HOME=/config -v ~/spark-proxy/Caddyfile:/etc/caddy/Caddyfile:ro \
  -v ~/spark-proxy/data:/data -v ~/spark-proxy/config:/config spark-caddy:2.10-cf
```

Ports bind all IPv4 addresses and no IPv6: binding the Wi-Fi DHCP address
made a container fail to start when Docker came up before the network after
a reboot, and a global IPv6 address would bypass the router. The `--memory`
caps do not bound CUDA allocations on the GB10 (unified memory is not charged
to the container's cgroup): `docker stats` showed 3.5 GB for llama-server
while it held ~33 GB, and 7 GB for ComfyUI while it held 46 GB. llama-server
allocates its weights and KV cache once at start; ComfyUI keeps the last
models loaded.

The router (2026-12-02): a request naming a model that is not resident
loads it first (Gemma: ~60-75 s cold, then ~2 s for a short answer);
`GET /models` (token) shows each model's state; `POST /models/load` and
`/models/unload` with `{"model": ...}`. Memory is shared with ComfyUI, so
`ltx-api` checks `MemAvailable` before each job it sends to ComfyUI and,
below `STUDIO_FREE_GB` (64), unloads the router's models (key in
`~/comfy-ltx/api/state/llm_token`, 600). The other way is not guarded: a
large model asked for while ComfyUI holds a big workflow can still run the
machine out of memory.

Gemma on the GB10 through Caddy: ~45-50 tokens/s generated per request,
~2100 tokens/s prompt, MTP draft acceptance ~32%; vision works with
data-URL images. With the default `-ub 512` llama-server capped Gemma's image
budget at 512 tokens (the model allows 1120; a 768 px photo went in as ~160),
which hid small background objects from defect checks. With `-ub 2048` and
min = max = 1120 every image is read at full detail: ~1200 prompt tokens,
~3 s per image warm.

Without `USER`/`LOGNAME`, ComfyUI's text encoding fails as a non-root user in
the container (`getpwuid(): uid not found`). Remove everything with
`docker rm -f comfy-ltx ltx-api llm gemma-26b spark-caddy; docker network rm ltx-net; rm -rf ~/comfy-ltx ~/llm-gemma ~/spark-proxy`
(and `docker rmi` the images).
