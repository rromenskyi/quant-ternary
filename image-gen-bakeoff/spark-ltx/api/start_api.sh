#!/bin/bash
# runs inside python:3.12-slim as the host user; code in /app, state in /state, ComfyUI output read-only in /out
set -e
if [ ! -x /app/venv/bin/uvicorn ]; then
  python -m venv /app/venv
  /app/venv/bin/pip install -q fastapi==0.115.12 uvicorn==0.34.2 httpx==0.28.1
fi
cd /app && exec /app/venv/bin/uvicorn app:app --host 0.0.0.0 --port 8190 --workers 1
