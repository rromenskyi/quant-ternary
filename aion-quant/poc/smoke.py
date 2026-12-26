"""Ask a running OpenAI-compatible server the same few things.  python smoke.py PORT NAME [MODEL]"""
import json
import re
import sys
import time
import urllib.request

port, name = sys.argv[1:3]
model = sys.argv[3] if len(sys.argv) > 3 else "default_model"


def ask(messages, **kw):
    b = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 700, **kw}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(r, timeout=300))
    return d["choices"][0], d["usage"]["completion_tokens"] / (time.time() - t)


def u(s):
    return [{"role": "user", "content": s}]


text = ("The city library will close its main reading room from March 3 to April 14 for roof repairs. Loans, returns and the "
        "children's section stay open in the annex on Elm Street. Study rooms can be booked online from February 20. "
        "The library expects the work to cost 1.2 million dollars, paid from the city's maintenance fund.")
tool = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}]
T = [("math", "A shop sells pens at 3 for $2. How much do 12 pens cost? End with just the amount.", r"\$?8\b"),
     ("german", "Übersetze ins Deutsche: The train leaves at seven tomorrow morning.", r"(?i)zug.*sieben|sieben.*zug|zug.*7"),
     ("spanish", "¿Cuál es la capital de Perú? Responde en una frase.", r"Lima"),
     ("japanese", "日本の首都はどこですか？一文で答えてください。", r"東京"),
     ("code", "Write a Python function is_palindrome(s) that ignores case and spaces. Code only.", r"def is_palindrome"),
     ("summary", f"Summarize in one sentence:\n\n{text}", r"(?i)roof|repair")]
ok = 0
for k, q, want in T:
    c, tps = ask(u(q))
    a = c["message"].get("content") or ""
    good = bool(re.search(want, a, re.S)) and c["finish_reason"] == "stop" and "<|" not in a
    ok += good
    if not good or k == "summary":
        print(f"  {name} {k} {'ok' if good else 'BAD'} {c['finish_reason']}: {a[:240]!r}")
c, _ = ask(u("What's the weather in Provo in Celsius? Use the tool."), tools=tool)
calls = c["message"].get("tool_calls") or []
f = calls[0]["function"] if calls else {}
args = json.loads(f["arguments"]) if isinstance(f.get("arguments"), str) else f.get("arguments") or {}
good = f.get("name") == "get_weather" and "provo" in str(args.get("city", "")).lower()
ok += good
if not good:
    print(f"  {name} tool BAD: {json.dumps(c['message'])[:300]}")
print(f"{name}: {ok}/{len(T) + 1}, {tps:.0f} tok/s in the last text answer")
