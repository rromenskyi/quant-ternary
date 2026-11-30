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
- `ltx-api` — `api/app.py` (FastAPI) on port 8190, all IPv4 addresses and no IPv6 (binding the
  Wi-Fi DHCP address made the container fail to start when Docker came up
  before the network after a reboot; a global IPv6 address would expose it
  directly). Bearer token from
  `~/comfy-ltx/api/state/token` (600). Jobs are async:

```
POST   /v1/videos               {"prompt", "seconds" 1-10, "seed"?, "size"?, "negative_prompt"?, "image"?: base64}
GET    /v1/videos/{id}          queued | running | completed | failed (+ queue_position)
GET    /v1/videos/{id}/content  video/mp4
DELETE /v1/videos/{id}
POST   /v1/images               {"prompt", "model"?, "size"?, "seed"?}
GET    /v1/images/{id}, /v1/images/{id}/content (image/png), DELETE /v1/images/{id}
GET    /healthz                 no token
```

Image models (`api/image_graphs.py`, the bake-off settings): `flux3-klein`
(default, ~22 s at 1920x1088, ~31 s after a model switch), `flux3-klein-base`
(~128-142 s), `z-image-turbo` (15-22 s), `ming-image-0.2` (2560x1440, 46-55 s).

Sizes: 1280x704 (default), 960x544, 768x448, 704x1280, 544x960. `image`
makes it image-to-video (first frame). At most 8 jobs waiting.

Speed on the GB10 (bf16): 94-122 s per 5 s clip at 1280x704; through the API,
4 s 960x544 text-to-video 52 s, 4 s 1280x704 image-to-video 100 s; the longest
allowed job, 10 s 1280x704 text-to-video, 174 s. Free memory stayed above 42 GB
(10 s jobs) and 64 GB (5 s jobs) of 121.

Start (both use `--restart unless-stopped`):

```sh
docker network create ltx-net
docker run -d --name comfy-ltx --restart unless-stopped --user $(id -u):$(id -g) \
  -e HOME=/w/home -e USER=$(id -un) -e LOGNAME=$(id -un) --network ltx-net \
  --gpus all --ipc=host --memory=90g --memory-swap=90g -p 127.0.0.1:8188:8188 \
  -v ~/comfy-ltx:/w nvcr.io/nvidia/pytorch:26.10-py3 bash /w/start.sh
docker run -d --name ltx-api --restart unless-stopped --user $(id -u):$(id -g) \
  -e HOME=/app --network ltx-net -p 0.0.0.0:8190:8190 -v ~/comfy-ltx/api:/app \
  -v ~/comfy-ltx/api/state:/state -v ~/comfy-ltx/output/api:/out/api -v ~/comfy-ltx/input:/in python:3.12-slim bash /app/start_api.sh
```

Without `USER`/`LOGNAME`, ComfyUI's text encoding fails as a non-root user in
the container (`getpwuid(): uid not found`). Remove everything with
`docker rm -f comfy-ltx ltx-api; docker network rm ltx-net; rm -rf ~/comfy-ltx`
(and `docker rmi` the two images).
