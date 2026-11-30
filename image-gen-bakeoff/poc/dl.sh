#!/bin/bash
# fetch each file into ComfyUI/models/<dir>/<basename>, image models first
M=/workspace/runpod-slim/ComfyUI/models
C=/workspace/hfcache
while read dir repo path; do
  [ -z "$dir" ] && continue
  dst=$M/$dir/$(basename $path)
  [ -s "$dst" ] && { echo "SKIP $dst"; continue; }
  mkdir -p $M/$dir
  t0=$(date +%s)
  if hf download "$repo" "$path" --local-dir $C/$repo >/dev/null 2>/workspace/dl.err; then
    mv $C/$repo/$path "$dst" && echo "OK $(du -h "$dst" | cut -f1) $dst $(( $(date +%s)-t0 ))s"
  else
    echo "FAIL $repo $path"; tail -3 /workspace/dl.err
  fi
done < /workspace/dl.list
echo DL_DONE
