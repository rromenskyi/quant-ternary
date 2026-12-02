"""A small token-protected HTTP API over ComfyUI for LTX-2.5 video jobs.

ComfyUI itself listens only on the Docker network; this service is the one
port clients reach. Jobs are asynchronous (a clip takes minutes):

    POST   /v1/videos               {"prompt", "seconds"?, "seed"?, "size"?, "negative_prompt"?, "image"?: base64}
                                    -> 202 {"id", "status"}
    GET    /v1/videos/{id}          -> {"id", "status": queued|running|completed|failed, "queue_position"?, ...}
    GET    /v1/videos/{id}/content  -> video/mp4 (when completed)
    DELETE /v1/videos/{id}          -> cancels a queued/running job, deletes its file
    POST   /v1/images               {"prompt", "model"?, "size"?, "seed"?, "image"?: base64, "megapixels"?}
                                    -> 202 {"id", "status"}
           (models: flux3-klein, flux3-klein-base, z-image-turbo, ming-image-0.2; with "image"
           the prompt is an edit instruction for that photo, all but z-image-turbo)
    GET    /v1/images/{id}, /v1/images/{id}/content (image/png), DELETE /v1/images/{id}
    POST   /v1/images/{id}/again, /v1/videos/{id}/again
                                    -> 202 a new job with the same settings (and photo/first frame), new seed
    GET    /v1/jobs?tag=&limit=     -> {"data": [...]} newest first (jobs created with that tag)
    GET    /healthz, GET /          (no token; / is the web page in ui/index.html)

Every other call needs `Authorization: Bearer <token>`. The token file is read
at start; every non-empty line is a valid token (one per user, so one can be
revoked without the others).
"""

from __future__ import annotations

import base64
import hmac
import json
import os
import random
import shutil
import threading
import time
import uuid
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from image_graphs import IMAGE_SIZES, MODELS
from ltx_graph import build

COMFY = os.environ.get("COMFY_URL", "http://comfy-ltx:8188")
OUT = Path(os.environ.get("COMFY_OUTPUT", "/out"))
STATE = Path(os.environ.get("STATE_DIR", "/state"))
INPUT = Path(os.environ.get("COMFY_INPUT", "/in"))
TOKENS = [t.strip() for t in (STATE / "token").read_text().splitlines() if t.strip() and not t.startswith("#")]
UI = Path(__file__).parent / "ui" / "index.html"
MAX_PENDING = int(os.environ.get("MAX_PENDING", "8"))
SIZES = {"1280x704": (1280, 704), "960x544": (960, 544), "768x448": (768, 448),
         "704x1280": (704, 1280), "544x960": (544, 960)}

# The Spark's memory is shared with the LLM router (llama-server in router mode,
# container "llm"): before a job goes to ComfyUI, unload its models when less than
# STUDIO_FREE_GB is available. The router's key sits in /state/llm_token.
LLM = os.environ.get("LLM_URL", "http://llm:8080")
LLM_TOKEN = STATE / "llm_token"
STUDIO_FREE_GB = float(os.environ.get("STUDIO_FREE_GB", "64"))


def _mem_available_gb() -> float | None:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return None


def _free_llm() -> None:
    try:
        avail = _mem_available_gb()
        if avail is None or avail >= STUDIO_FREE_GB or not LLM_TOKEN.exists():
            return
        h = {"Authorization": "Bearer " + LLM_TOKEN.read_text().strip()}
        for m in httpx.get(LLM + "/models", headers=h, timeout=10).json().get("data", []):
            if (m.get("status") or {}).get("value", "unloaded") != "unloaded":
                httpx.post(LLM + "/models/unload", json={"model": m["id"]}, headers=h, timeout=120)
    except Exception:  # the router being down must not stop the Studio
        pass


app = FastAPI(title="Spark video and image API", version="1.2")
_lock = threading.Lock()
_jobs_path = STATE / "jobs.json"
jobs: dict = json.loads(_jobs_path.read_text()) if _jobs_path.exists() else {}


def _save() -> None:
    tmp = _jobs_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, indent=1))
    tmp.replace(_jobs_path)


def auth(authorization: str = Header(default="")) -> None:
    scheme, _, token = authorization.partition(" ")
    ok = any(hmac.compare_digest(token.encode(), t.encode()) for t in TOKENS)
    if scheme.lower() != "bearer" or not ok:
        raise HTTPException(401, "missing or wrong bearer token", headers={"WWW-Authenticate": "Bearer"})


class VideoRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    seconds: int = Field(5, ge=1, le=10)
    seed: int | None = Field(None, ge=0, le=2**32 - 1)
    size: str = "1280x704"
    negative_prompt: str | None = Field(None, max_length=2000)
    image: str | None = Field(None, description="base64 PNG/JPEG: first frame (image-to-video)")
    tag: str | None = Field(None, max_length=32, description="free label; GET /v1/jobs?tag= lists by it")


def _comfy(method: str, path: str, **kw) -> httpx.Response:
    r = httpx.request(method, COMFY + path, timeout=60, **kw)
    r.raise_for_status()
    return r


def _refresh(job: dict) -> dict:
    if job["status"] in ("completed", "failed", "cancelled", "deleted"):
        return job
    h = _comfy("GET", f"/history/{job['prompt_id']}").json()
    job.pop("queue_position", None)
    if job["prompt_id"] in h:
        entry = h[job["prompt_id"]]
        if entry["status"].get("status_str") == "error":
            msgs = [m for m in entry["status"].get("messages", []) if m[0] == "execution_error"]
            job.update(status="failed", error=(msgs[0][1].get("exception_message", "") if msgs else "error")[:500])
        else:
            out = entry["outputs"]["save"]
            item = (out.get("images") or out.get("videos") or out.get("gifs"))[0]
            job.update(status="completed", file=str(Path(item.get("subfolder", "")) / item["filename"]),
                       finished=time.time())
            if job.get("mode") == "edit":  # the size follows the photo: read it from the PNG header
                try:
                    with open(OUT / job["file"], "rb") as f:
                        hdr = f.read(24)
                    job["size"] = f"{int.from_bytes(hdr[16:20], 'big')}x{int.from_bytes(hdr[20:24], 'big')}"
                except OSError:
                    pass
        return job
    q = _comfy("GET", "/queue").json()
    if any(x[1] == job["prompt_id"] for x in q["queue_running"]):
        job["status"] = "running"
        job.setdefault("started", time.time())
    else:
        pending = sorted(q["queue_pending"], key=lambda x: x[0])
        pos = [i for i, x in enumerate(pending) if x[1] == job["prompt_id"]]
        job["status"] = "queued" if pos else "failed"
        if pos:
            job["queue_position"] = pos[0] + 1
        else:
            job["error"] = "job is no longer in ComfyUI's queue or history"
    return job


def _public(job: dict) -> dict:
    keys = ("id", "status", "created", "started", "finished", "queue_position", "error", "seconds", "size", "seed",
            "mode", "megapixels", "model", "prompt", "tag")
    d = {k: job[k] for k in keys if k in job}
    d["kind"] = job.get("kind", "video")
    if job["status"] == "completed":
        d["content_url"] = f"/v1/{job.get('kind', 'video')}s/{job['id']}/content"
    return d


@app.get("/", include_in_schema=False)
def ui() -> HTMLResponse:
    return HTMLResponse(UI.read_text(), headers={"Cache-Control": "no-cache"})


@app.get("/v1/jobs", dependencies=[Depends(auth)])
def list_jobs(tag: str | None = None, limit: int = 60) -> dict:
    with _lock:
        sel = [j for j in jobs.values() if j.get("tag") == tag and j["status"] not in ("deleted", "cancelled")]
        sel = sorted(sel, key=lambda j: j["created"], reverse=True)[:max(1, min(limit, 200))]
        for j in sel:
            if j["status"] in ("queued", "running"):
                try:
                    _refresh(j)
                except httpx.HTTPError:
                    pass
        _save()
        return {"data": [_public(j) for j in sel]}


@app.get("/healthz")
def healthz() -> dict:
    try:
        _comfy("GET", "/system_stats")
        return {"ok": True}
    except Exception as e:
        raise HTTPException(503, f"ComfyUI unreachable: {type(e).__name__}")


def _stage(src: Path, jid: str) -> str:
    """Copy another job's uploaded photo/frame to api_<jid>.png (for /again)."""
    shutil.copyfile(src, INPUT / f"api_{jid}.png")
    return f"api_{jid}.png"


def _upload(b64: str, jid: str) -> str:
    """Put a base64 PNG/JPEG into ComfyUI's input folder as api_<jid>.png (removed
    again when the job is deleted); returns the name LoadImage takes."""
    try:
        raw = base64.b64decode(b64, validate=True)
    except Exception:
        raise HTTPException(422, "image is not valid base64")
    if len(raw) > 20 * 2**20:
        raise HTTPException(413, "image over 20 MB")
    r = _comfy("POST", "/upload/image", files={"image": (f"api_{jid}.png", raw)},
               data={"type": "input", "overwrite": "true"}).json()
    return r["name"] if not r.get("subfolder") else f"{r['subfolder']}/{r['name']}"


@app.post("/v1/videos", status_code=202, dependencies=[Depends(auth)])
def create(req: VideoRequest) -> dict:
    return _create_video(req)


def _create_video(req: VideoRequest, image_from: Path | None = None) -> dict:
    if req.size not in SIZES:
        raise HTTPException(422, f"size must be one of {sorted(SIZES)}")
    q = _comfy("GET", "/queue").json()
    if len(q["queue_pending"]) >= MAX_PENDING:
        raise HTTPException(429, f"queue is full ({MAX_PENDING} waiting); try later")
    jid = uuid.uuid4().hex[:16]
    seed = req.seed if req.seed is not None else random.randrange(2**32)
    image_name = _stage(image_from, jid) if image_from else _upload(req.image, jid) if req.image else None
    w, h = SIZES[req.size]
    kw = {"negative": req.negative_prompt} if req.negative_prompt else {}
    graph = build(req.prompt, seed, req.seconds, w, h, f"api/{jid}", image=image_name, **kw)
    _free_llm()
    r = httpx.post(COMFY + "/prompt", json={"prompt": graph}, timeout=60)
    if r.status_code != 200:
        raise HTTPException(502, f"ComfyUI rejected the job: {r.text[:300]}")
    job = {"id": jid, "prompt_id": r.json()["prompt_id"], "status": "queued", "created": time.time(),
           "seconds": req.seconds, "size": req.size, "seed": seed, "mode": "i2v" if image_name else "t2v",
           "prompt": req.prompt, "tag": req.tag}
    if req.negative_prompt:
        job["negative_prompt"] = req.negative_prompt
    with _lock:
        jobs[jid] = job
        _save()
    return _public(job)


class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    model: str = "flux3-klein"
    size: str | None = None
    seed: int | None = Field(None, ge=0, le=2**32 - 1)
    tag: str | None = Field(None, max_length=32)
    image: str | None = None  # base64 photo to edit; the prompt then says what to change
    megapixels: float = Field(1.0, ge=0.25, le=2.0)  # edit only: size of the photo going in and of the result


@app.post("/v1/images", status_code=202, dependencies=[Depends(auth)])
def create_image(req: ImageRequest) -> dict:
    return _create_image(req)


def _create_image(req: ImageRequest, image_from: Path | None = None) -> dict:
    if req.model not in MODELS:
        raise HTTPException(422, f"model must be one of {sorted(MODELS)}")
    builder, default_size, can_edit = MODELS[req.model]
    if req.image or image_from:
        if not can_edit:
            raise HTTPException(422, f"{req.model} cannot edit; use one of "
                                     f"{sorted(m for m, v in MODELS.items() if v[2])}")
        if req.size:
            raise HTTPException(422, "size is not used with image: the result keeps the photo's shape "
                                     "(set megapixels instead)")
        size, w, h = None, None, None
    else:
        size = req.size or default_size
        if size not in IMAGE_SIZES:
            raise HTTPException(422, f"size must be one of {sorted(IMAGE_SIZES)}")
        w, h = map(int, size.split("x"))
    q = _comfy("GET", "/queue").json()
    if len(q["queue_pending"]) >= MAX_PENDING:
        raise HTTPException(429, f"queue is full ({MAX_PENDING} waiting); try later")
    jid = uuid.uuid4().hex[:16]
    seed = req.seed if req.seed is not None else random.randrange(2**32)
    src = _stage(image_from, jid) if image_from else _upload(req.image, jid) if req.image else None
    edit = {"refs": (src,), "ref_mp": req.megapixels} if src else {}
    _free_llm()
    r = httpx.post(COMFY + "/prompt", json={"prompt": builder(req.prompt, seed, w, h, f"api/{jid}", **edit)},
                   timeout=60)
    if r.status_code != 200:
        if edit:
            (INPUT / f"api_{jid}.png").unlink(missing_ok=True)
        raise HTTPException(502, f"ComfyUI rejected the job: {r.text[:300]}")
    job = {"id": jid, "kind": "image", "prompt_id": r.json()["prompt_id"], "status": "queued",
           "created": time.time(), "model": req.model, "size": size, "seed": seed, "prompt": req.prompt,
           "tag": req.tag}
    if edit:
        job.update(mode="edit", megapixels=req.megapixels)
    with _lock:
        jobs[jid] = job
        _save()
    return _public(job)


def _get(jid: str, kind: str = "video") -> dict:
    job = jobs.get(jid)
    if not job or job.get("kind", "video") != kind:
        raise HTTPException(404, f"no such {kind}")
    return job


def _status(jid: str, kind: str) -> dict:
    with _lock:
        job = _refresh(_get(jid, kind))
        _save()
    return _public(job)


def _content(jid: str, kind: str):
    with _lock:
        job = _refresh(_get(jid, kind))
        _save()
    if job["status"] != "completed":
        raise HTTPException(409, f"{kind} is {job['status']}")
    path = (OUT / job["file"]).resolve()
    if not path.is_relative_to(OUT.resolve()) or not path.exists():
        raise HTTPException(410, f"{kind} file is gone")
    media = {".mp4": "video/mp4", ".png": "image/png", ".webm": "video/webm"}.get(path.suffix, "application/octet-stream")
    return FileResponse(path, media_type=media, filename=f"{jid}{path.suffix}")


@app.get("/v1/videos/{jid}", dependencies=[Depends(auth)])
def status(jid: str) -> dict:
    return _status(jid, "video")


@app.get("/v1/videos/{jid}/content", dependencies=[Depends(auth)])
def content(jid: str):
    return _content(jid, "video")


@app.get("/v1/images/{jid}", dependencies=[Depends(auth)])
def image_status(jid: str) -> dict:
    return _status(jid, "image")


@app.get("/v1/images/{jid}/content", dependencies=[Depends(auth)])
def image_content(jid: str):
    return _content(jid, "image")


def _again(jid: str, kind: str) -> dict:
    with _lock:
        old = dict(_get(jid, kind))
    if not old.get("prompt"):
        raise HTTPException(409, "this job predates /again (no stored prompt)")
    src = None
    if old.get("mode") in ("i2v", "edit"):
        src = INPUT / f"api_{jid}.png"
        if not src.exists():
            raise HTTPException(410, "the job's photo was deleted with it")
    if kind == "video":
        return _create_video(VideoRequest(prompt=old["prompt"], seconds=old["seconds"], size=old["size"],
                                          negative_prompt=old.get("negative_prompt"), tag=old.get("tag")), src)
    return _create_image(ImageRequest(prompt=old["prompt"], model=old["model"],
                                      size=None if src else old.get("size"), tag=old.get("tag"),
                                      megapixels=old.get("megapixels", 1.0)), src)


@app.post("/v1/images/{jid}/again", status_code=202, dependencies=[Depends(auth)])
def image_again(jid: str) -> dict:
    return _again(jid, "image")


@app.post("/v1/videos/{jid}/again", status_code=202, dependencies=[Depends(auth)])
def video_again(jid: str) -> dict:
    return _again(jid, "video")


@app.delete("/v1/images/{jid}", dependencies=[Depends(auth)])
def delete_image(jid: str) -> dict:
    return _delete(jid, "image")


@app.delete("/v1/videos/{jid}", dependencies=[Depends(auth)])
def delete(jid: str) -> dict:
    return _delete(jid, "video")


def _delete(jid: str, kind: str) -> dict:
    with _lock:
        job = _refresh(_get(jid, kind))
        if job["status"] == "queued":
            _comfy("POST", "/queue", json={"delete": [job["prompt_id"]]})
        elif job["status"] == "running":
            _comfy("POST", "/interrupt", json={"prompt_id": job["prompt_id"]})
        if job.get("file"):
            p = (OUT / job["file"]).resolve()
            if p.is_relative_to(OUT.resolve()):
                try:
                    p.unlink(missing_ok=True)
                except OSError as e:
                    raise HTTPException(500, f"could not delete the file: {e.strerror}")
        if job.get("mode") in ("i2v", "edit"):
            (INPUT / f"api_{jid}.png").unlink(missing_ok=True)  # the uploaded first frame or photo
        job["status"] = "cancelled" if job["status"] in ("queued", "running") else "deleted"
        _save()
    return _public(job)
