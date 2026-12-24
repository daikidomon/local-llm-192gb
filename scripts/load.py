#!/usr/bin/env python3
"""決まった秒数だけ負荷をかけ続けて、合計の速さを測る。1枚に1つずつ、2つ同時に動かしたときの比較に使う。
usage: load.py --urls http://127.0.0.1:8100[,http://127.0.0.1:8200] --users 10 --seconds 60 [--prompt-tokens 0 --text FILE] [--out FILE.json]
  --users は1つのURLあたりの人数。--prompt-tokens を付けると、長い資料を読ませる負荷(読む側の計算で一番電力を使う)になる。
"""
import argparse, asyncio, json, statistics as st, subprocess, threading, time
import aiohttp

class Gpu(threading.Thread):
    def __init__(self): super().__init__(daemon=True); self.rows = []; self.on = True
    def run(self):
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,power.draw,memory.used,temperature.gpu,clocks.sm", "--format=csv,noheader,nounits", "-lms", "1000"], stdout=subprocess.PIPE, text=True)
        for l in p.stdout:
            v = [x.strip() for x in l.split(",")]; self.rows.append((time.time(), int(v[0]), *map(float, v[1:])))
            if not self.on: break
        p.terminate()

async def worker(s, url, a, end, tok, k, doc):
    i = 0
    while time.time() < end:
        i += 1; body = f"（{k}-{i}）" + (f"{doc[(k*977+i*131)%1000:][:a.prompt_tokens]}\n上の文章を3行でまとめてください。" if doc else "業務マニュアルの作り方を、くわしく書いてください。")
        async with s.post(url + "/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": body}], "max_tokens": 64 if doc else 512,
                          "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}) as r:
            if r.status != 200: tok["err"] += 1; tok["msg"] = (await r.text())[:300]; await asyncio.sleep(1); continue
            po = pi = 0
            async for raw in r.content:
                l = raw.decode().strip()
                if l.startswith("data: {") and time.time() <= end:
                    u = json.loads(l[6:]).get("usage")
                    if u: tok["out"] += u["completion_tokens"] - po; tok["in"] += u["prompt_tokens"] - pi; po, pi = u["completion_tokens"], u["prompt_tokens"]
            tok["req"] += time.time() <= end

async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--urls", required=True); ap.add_argument("--users", type=int, default=10); ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--prompt-tokens", type=int, default=0, help="文字数(目安: 1文字≒0.7〜1トークン)"); ap.add_argument("--text"); ap.add_argument("--out"); a = ap.parse_args()
    urls = a.urls.split(","); doc = open(a.text, encoding="utf-8").read()[: a.prompt_tokens + 1000] if a.prompt_tokens else None
    g = Gpu(); g.start(); t0 = time.time(); end = t0 + a.seconds; tok = [{"out": 0, "in": 0, "req": 0, "err": 0} for _ in urls]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900), connector=aiohttp.TCPConnector(limit=0), read_bufsize=2**20) as s:
        ts = [asyncio.create_task(worker(s, u, a, end, tok[j], k, doc)) for j, u in enumerate(urls) for k in range(a.users)]
        while time.time() < end:
            await asyncio.sleep(5); last = {r[1]: r[2] for r in g.rows[-2:]}; print(f"{time.time()-t0:5.0f}s  GPU合計 {sum(last.values()):5.0f} W", flush=True)
        await asyncio.gather(*ts)
    g.on = False; by = {}
    for r in g.rows:
        if t0 + 5 <= r[0] <= end: by.setdefault(r[1], []).append(r)
    n = min(map(len, by.values())); tot = [sum(by[i][j][2] for i in by) for j in range(n)]
    res = {"users_per_url": a.users, "urls": len(urls), "seconds": a.seconds, "prompt_chars": a.prompt_tokens, "out_tps": [round(t["out"] / a.seconds, 1) for t in tok], "in_tps": [round(t["in"] / a.seconds, 1) for t in tok],
           "requests": [t["req"] for t in tok], "errors": [t["err"] for t in tok], "gpu_total_w_mean": round(st.mean(tot), 1), "gpu_total_w_max": round(max(tot), 1),
           "per_gpu_w_mean": {i: round(st.mean(r[2] for r in v), 1) for i, v in by.items()}, "temp_max": {i: max(r[4] for r in v) for i, v in by.items()}, "msg": [t.get("msg") for t in tok if t.get("msg")]}
    print(json.dumps(res, ensure_ascii=False))
    if a.out: json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
asyncio.run(main())
