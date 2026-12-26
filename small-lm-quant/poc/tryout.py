"""Real questions to a running llama-server; full answers go to a JSON file.  python tryout.py PORT NAME OUT think|nothink [en]"""
import concurrent.futures as cf, json, sys, time, urllib.request
port, name, out, mode = sys.argv[1:5]
LOG = """2026-12-24 21:03:11 WARN  pool-2 disk usage 91% on /srv
2026-12-24 21:07:45 ERROR backup.service: rsync exited with code 12
2026-12-24 21:07:46 INFO  backup.service: retry in 600 s
2026-12-24 21:17:50 ERROR backup.service: rsync: write failed on "/srv/backup/db.tar": No space left on device (28)"""
Q = {
 "ru_explain": "Объясни простыми словами, чем KV-кеш отличается от контекста модели. 3-4 предложения.",
 "ru_log": "Вот лог сервера. Что сломалось, почему, и какие две команды выполнить первыми?\n\n" + LOG,
 "ru_mail": "Перепиши вежливо и коротко, по-русски: «где мой заказ, уже неделю жду, вы там вообще работаете?»",
 "ru_logic": "У Ани три брата, у каждого брата по две сестры. Сколько всего детей в семье? Ответь числом и одним предложением объясни.",
 "ru_json": "Извлеки данные в JSON с полями name, date, amount, currency. Только JSON: «Счёт №4471 от 3 марта 2026 для Ивана Петрова на сумму 1 250,50 евро».",
 "en_code": "Write a Python function merge_intervals(intervals) that merges overlapping closed intervals and returns them sorted. Code only.",
 "en_bug": "Find the bug and give the fixed line:\n\ndef avg(xs):\n    total = 0\n    for i in range(1, len(xs)):\n        total += xs[i]\n    return total / len(xs)",
 "en_math": "A tank fills in 6 hours with pipe A and in 9 hours with pipe B. A drain empties it in 12 hours. With all three open, how long to fill it from empty? Give the exact fraction.",
}
EN = {
 "explain": "Explain in simple words how the KV cache differs from the model's context. 3-4 sentences.",
 "log": "Here is a server log. What broke, why, and which two commands should I run first?\n\n" + LOG,
 "mail": "Rewrite politely and briefly: \"where is my order, I've been waiting a week, do you people even work?\"",
 "logic": "Anna has three brothers. Each brother has two sisters. How many children are in the family? Give the number and one sentence of explanation.",
 "json": "Extract JSON with the fields name, date (ISO), amount (number), currency (ISO code). JSON only: \"Invoice No. 4471 of 3 March 2026 for Ivan Petrov, total 1,250.50 euros\".",
 "sql": "Tables: users(id, name), orders(id, user_id, total, created_at). Write one PostgreSQL query: the top 3 users by total spending in 2026, including the sum. SQL only.",
 "summary": "Summarize in exactly two bullet points: The city council voted 7-2 on Tuesday to close Main Street to cars on weekends from May to September. Shop owners asked for a one-month trial first, but the council rejected it. Buses will be rerouted via Oak Avenue, and the policy will be reviewed in October.",
 "facts": "Answer each in a few words: 1) capital of Australia; 2) chemical symbol of tungsten; 3) who wrote 'The Master and Margarita'; 4) default PostgreSQL port; 5) year the Berlin Wall fell.",
}
if len(sys.argv) > 5: Q = EN
tool = [{"type": "function", "function": {"name": "run_shell", "description": "Run a shell command and return its output", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
def ask(k, q, **kw):
    b = {"messages": [{"role": "user", "content": q}], "temperature": 0.6 if "Nanbeige" in name else 1.0, "top_p": 0.95, "seed": 1, "max_tokens": 12000 if mode == "think" else 1500, "chat_template_kwargs": {"enable_thinking": mode == "think"}, **kw}
    t = time.time(); d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    c = d["choices"][0]; m = c["message"]
    return k, {"finish": c["finish_reason"], "tokens": d["usage"]["completion_tokens"], "s": round(time.time() - t, 1), "answer": m.get("content"), "calls": m.get("tool_calls"), "think": len(m.get("reasoning_content") or "")}
with cf.ThreadPoolExecutor(9) as ex:
    fs = [ex.submit(ask, k, q) for k, q in Q.items()] + [ex.submit(ask, "tool", "Check how much free space is left on /srv." if len(sys.argv) > 5 else "Посмотри, сколько свободного места на диске /srv.", tools=tool)]
    r = dict(f.result() for f in fs)
json.dump(r, open(out, "w"), ensure_ascii=False, indent=1)
for k, v in r.items(): print(name, mode, k, v["finish"], v["tokens"], "tok", v["s"], "s")
