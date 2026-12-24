#!/usr/bin/env python3
"""同じ質問を3回して、最初の1文字・答えの1文字目・終わるまでの時間を測る。usage: q.py URL OUT.json EXTRA_JSON [max_tokens]"""
import sys, json, time, statistics as st, urllib.request
Q = "VRAMとメインメモリの違いを、パソコンに詳しくない人にも分かるように、たとえ話を使って400字くらいで説明してください。"
url, out, extra = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); mt = int(sys.argv[4]) if len(sys.argv) > 4 else 3000; rs = []
for i in range(3):
    b = {"model": "m", "messages": [{"role": "user", "content": Q}], "max_tokens": mt, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, **extra}
    t = time.perf_counter(); first = ans = last = None; txt = rea = ""; u = {}; fin = None
    for l in urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900):
        l = l.decode().strip()
        if not l.startswith("data: {"): continue
        d = json.loads(l[6:]); u = d.get("usage") or u; now = time.perf_counter() - t
        for c in d["choices"]:
            r = c["delta"].get("reasoning") or c["delta"].get("reasoning_content") or ""; x = c["delta"].get("content") or ""; fin = c.get("finish_reason") or fin
            if r or x: first = first or now; last = now
            if x: ans = ans or now
            rea += r; txt += x
    n = u["completion_tokens"]; rs.append({"ttft": first, "tt_answer": ans, "total": last, "tokens": n, "tps": (n - 1) / (last - first), "finish": fin, "text": txt, "reasoning": rea})
json.dump({"extra": extra, "runs": rs}, open(out, "w"), ensure_ascii=False, indent=1)
f = lambda k: round(st.mean(r[k] for r in rs), 3) if all(r[k] for r in rs) else None
print({k: f(k) for k in ("ttft", "tt_answer", "total", "tps", "tokens")}, [r["finish"] for r in rs], "考えた文字数", [len(r["reasoning"]) for r in rs]); print("答え:", rs[0]["text"][:260].replace("\n", " ")); print("思考の終わり:", rs[0]["reasoning"][-160:].replace("\n", " "))
