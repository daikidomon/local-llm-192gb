#!/usr/bin/env python3
"""長い文章を実際に読ませて、エラーなく読めるか・待ち時間・途中に埋めた合言葉を答えられるかを見る。
usage: ctx.py MODEL_DIR --url URL --text FILE --tokens 100000,200000 [--extra JSON]"""
import argparse, json, os, time, urllib.request, urllib.error
from tokenizers import Tokenizer
ap = argparse.ArgumentParser(); ap.add_argument("model_dir"); ap.add_argument("--url", default="http://127.0.0.1:8100"); ap.add_argument("--text", required=True)
ap.add_argument("--tokens", required=True); ap.add_argument("--extra", default="{}"); a = ap.parse_args()
tok = Tokenizer.from_file(os.path.join(a.model_dir, "tokenizer.json")); ids = tok.encode(open(a.text, encoding="utf-8").read(), add_special_tokens=False).ids
print("text tokens", len(ids))
for n in map(int, a.tokens.split(",")):
    x = (ids * (n // len(ids) + 1))[:n]; key = f"みかん{n % 9973}"; h = n // 2
    p = f"[{int(time.time())}]\n" + tok.decode(x[:h]) + f"\n\n【合言葉は「{key}」です】\n\n" + tok.decode(x[h:]) + "\n\n文章の途中に書かれていた合言葉を、合言葉だけ答えてください。"
    body = {"model": "m", "messages": [{"role": "user", "content": p}], "max_tokens": 900, "temperature": 0, **json.loads(a.extra)}
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
        ans = d["choices"][0]["message"].get("content") or ""; print(f"{n:>8} OK  prompt={d['usage']['prompt_tokens']} {time.time()-t:.1f}s 合言葉={'正解' if key in ans else '不正解'} [{ans[:60]!r}]", flush=True)
    except urllib.error.HTTPError as e: print(f"{n:>8} NG  HTTP {e.code} {e.read().decode()[:260]}", flush=True)
    except Exception as e: print(f"{n:>8} NG  {e!r}", flush=True)
