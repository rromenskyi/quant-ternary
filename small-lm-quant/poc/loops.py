"""How often does a build fail to finish thinking?  python loops.py PORT NAME [SEEDS] [LIMIT]"""
import concurrent.futures as cf, json, sys, urllib.request
port, name = sys.argv[1:3]; seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 8; limit = int(sys.argv[4]) if len(sys.argv) > 4 else 8000
Q = "Find the bug and give the fixed line:\n\ndef avg(xs):\n    total = 0\n    for i in range(1, len(xs)):\n        total += xs[i]\n    return total / len(xs)"
def ask(s):
    b = {"messages": [{"role": "user", "content": Q}], "temperature": 1.0, "top_p": 0.95, "top_k": 40, "min_p": 0.05, "seed": s, "max_tokens": limit}
    c = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1700))
    a = c["choices"][0]["message"].get("content") or ""
    return c["usage"]["completion_tokens"], c["choices"][0]["finish_reason"], "range(len(xs))" in a or "range(0, len(xs))" in a or "sum(xs)" in a
with cf.ThreadPoolExecutor(seeds) as ex: r = list(ex.map(ask, range(100, 100 + seeds)))
print(name, "finished", sum(x[1] == "stop" for x in r), "correct", sum(x[2] for x in r), "of", seeds, "tokens", sorted(x[0] for x in r), flush=True)
