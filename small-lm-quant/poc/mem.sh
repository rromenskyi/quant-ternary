#!/usr/bin/env bash
# What a GGUF takes with a full cache of CTX tokens (8-bit KV): the buffers llama-server allocates.  bash mem.sh NAME CTX PORT build...
n=$1 c=$2 p=$3; shift 3
for b in "$@"; do p=$((p+1)); ( l=/q/$n/logs/mem-$b-$c.log
  /app/llama-server -m /q/$n/gguf/$n-$b.gguf -ngl 99 -c $c -np 1 -fa on -ctk q8_0 -ctv q8_0 --jinja -v --port $p > $l 2>&1 & s=$!
  while kill -0 $s 2>/dev/null; do curl -sf localhost:$p/health >/dev/null && break; sleep 0.5; done
  t=$(curl -s localhost:$p/v1/chat/completions -d '{"messages":[{"role":"user","content":"Write SQL to count users per country."}],"max_tokens":300}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(round(d['timings']['predicted_per_second']))")
  kill $s; wait $s 2>/dev/null
  grep -E "buffer size" $l | python3 -c "
import re,sys; d={}
for x in sys.stdin:
    m=re.search(r'(\S+)\s+(model|KV|compute|output)\s+buffer size\s*=\s*([\d.]+) MiB',x)
    if m: d[m[1],m[2]]=float(m[3])
print('$n $b ctx $c:', ', '.join(f'{a} {k} {v:.0f}' for (a,k),v in d.items()), '| GPU total %.2f GB'%(sum(v for (a,k),v in d.items() if a.startswith('CUDA') and 'Host' not in a)*1048576/1e9), '| $t tok/s on a busy A100')" ) & done; wait
