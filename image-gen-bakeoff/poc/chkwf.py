import json, os, glob, re
M = "/workspace/runpod-slim/ComfyUI/models"
have = {os.path.basename(p) for p in glob.glob(M + "/**/*.safetensors", recursive=True)}
for wf in sorted(glob.glob("/workspace/runpod-slim/ComfyUI/user/default/workflows/*.json")):
    s = open(wf).read()
    refs = set(re.findall(r'"([^"/]+\.safetensors)"', s))
    miss = sorted(r for r in refs if r not in have)
    print(os.path.basename(wf)[:48].ljust(48), "MISSING: " + ", ".join(miss) if miss else "ok")
