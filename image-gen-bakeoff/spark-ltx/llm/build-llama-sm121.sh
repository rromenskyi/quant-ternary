#!/bin/bash
# Build llama.cpp's server image for the DGX Spark GPU (sm_121) from upstream source.
# The ghcr.io server-cuda image has no NVFP4 MMQ kernels for sm_121, which Nemotron 3.5 Bolt
# 74B-A9B 24GB needs ("quantize_mmq_nvfp4 has no device code"). Runs detached; log in
# ~/llm-gemma/build.log. Memory capped at 48 GB, 10 compile jobs.
set -e
TAG=${1:-b12939}   # llama.cpp release tag, e.g. bash -s -- b13016
mkdir -p ~/llm-gemma/src
cd ~/llm-gemma/src
rm -rf llama.cpp
git clone -q --depth 1 --branch $TAG https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git log --oneline -1
sed -i 's/cmake --build build --config Release -j$(nproc)/cmake --build build --config Release -j10/' .devops/cuda.Dockerfile
grep -n "cmake --build" .devops/cuda.Dockerfile
nohup env DOCKER_BUILDKIT=0 docker build --memory=48g --memory-swap=48g \
  -f .devops/cuda.Dockerfile --target server \
  --build-arg CUDA_VERSION=12.9.1 --build-arg CUDA_DOCKER_ARCH=121 --build-arg APP_VERSION=$TAG \
  -t local/llama.cpp:server-cuda-sm121-$TAG . > ~/llm-gemma/build.log 2>&1 &
echo "build started, pid $!"
