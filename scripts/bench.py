#!/usr/bin/env python3
"""測定スクリプト: 起動済みの vLLM に対して、同じ条件で速さ・VRAM・GPU の消費電力を測る。
usage: bench.py MODEL_DIR OUT_PREFIX --text FILE [--url URL] [--phases short,solo,long,multi] [--long-tokens N] [--users N[,N..]] [--runs 3]
  short 短い質問 / solo 1人で1500トークン書かせる / long 長い資料を読ませる / multi 同時に使う
"""
import argparse, asyncio, csv, json, os, statistics as st, subprocess, threading, time
import aiohttp
from tokenizers import Tokenizer

QUESTION = "VRAMとメインメモリの違いを、パソコンに詳しくない人にも分かるように、たとえ話を使って400字くらいで説明してください。"
TOPICS = ["社内の勉強会の案内文", "新しい複合機の使い方の説明", "クレームへのお詫びメール", "採用ページの紹介文", "週次会議の議事録のひな形",
          "展示会のお礼メール", "在宅勤務のルールの説明", "新商品の企画書のたたき台", "セキュリティ研修の要点", "経費精算の手順書"]

class Sampler(threading.Thread):
    """nvidia-smi を1秒ごとに記録する。"""
    def __init__(self, path):
        super().__init__(daemon=True); self.path = path; self.rows = []; self.stop_ = False
    def run(self):
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,power.draw,memory.used,utilization.gpu,temperature.gpu,clocks.sm",
                              "--format=csv,noheader,nounits", "-lms", "1000"], stdout=subprocess.PIPE, text=True)
        for line in p.stdout:
            v = [x.strip() for x in line.split(",")]
            self.rows.append((time.time(), int(v[0]), *[float(x) for x in v[1:]]))
            if self.stop_: break
        p.terminate()
    def save(self):
        with open(self.path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["time", "gpu", "power_w", "vram_mib", "util_pct", "temp_c", "sm_mhz"]); w.writerows(self.rows)
    def window(self, spans):
        """spans のあいだの、2枚合計の電力(平均・最大)とVRAM(最大)。立ち上がりを避けるため最初の1秒は除く。"""
        by = {}
        for r in self.rows:
            if any(a + 1.0 <= r[0] <= b + 0.2 for a, b in spans): by.setdefault(r[1], []).append(r)
        if not by: return {}
        n = min(len(v) for v in by.values())
        tot = [sum(by[g][i][2] for g in by) for i in range(n)]
        return {"samples": n, "power_total_mean": round(st.mean(tot), 1), "power_total_max": round(max(tot), 1),
                "power_per_gpu_mean": {g: round(st.mean(x[2] for x in v), 1) for g, v in by.items()},
                "power_per_gpu_max": {g: max(x[2] for x in v) for g, v in by.items()},
                "vram_mib": {g: max(x[3] for x in v) for g, v in by.items()}}

async def ask(s, a, content, max_tokens, ignore_eos=False):
    body = {"model": a.name, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": ignore_eos}
    if a.extra: body.update(json.loads(a.extra))
    t0 = time.time(); p0 = time.perf_counter(); first = answer = last = None; usage = None; txt = []; rea = []
    async with s.post(a.url + "/v1/chat/completions", json=body) as r:
        if r.status != 200: return {"error": r.status, "body": (await r.text())[:600]}
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:]); now = time.perf_counter() - p0
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                de = c.get("delta", {}); think = de.get("reasoning") or de.get("reasoning_content"); out = de.get("content")
                if think or out:
                    first = first if first is not None else now; last = now
                if think: rea.append(think)
                if out:
                    answer = answer if answer is not None else now; txt.append(out)
    n = usage["completion_tokens"] if usage else 0
    return {"start": t0, "end": t0 + (last or 0), "ttft": first, "tt_answer": answer, "total": last, "prompt_tokens": usage and usage["prompt_tokens"],
            "completion_tokens": n, "tps": (n - 1) / (last - first) if last and first is not None and last > first else None,
            "text": "".join(txt), "reasoning_chars": len("".join(rea))}

def mean(xs):
    xs = [x for x in xs if x is not None]; return round(st.mean(xs), 3) if xs else None

async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model_dir"); ap.add_argument("out"); ap.add_argument("--text", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8100"); ap.add_argument("--name", default="m"); ap.add_argument("--phases", default="short,solo,long,multi")
    ap.add_argument("--long-tokens", type=int, default=100000); ap.add_argument("--users", default="10"); ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--extra", default=""); a = ap.parse_args()
    res = {"model": a.model_dir, "date": time.strftime("%F %T"), "question": QUESTION}
    smp = Sampler(a.out + "_gpu.csv"); smp.start(); time.sleep(3)
    t = time.time(); res["loaded_idle"] = smp.window([(t - 3, t)])
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), read_bufsize=2**20) as s:
        await ask(s, a, "こんにちは", 32)  # ウォームアップ
        if "short" in a.phases:
            rs = [await ask(s, a, QUESTION, 3000) for _ in range(a.runs)]
            res["short"] = {"runs": rs, "ttft": mean([r.get("ttft") for r in rs]), "tt_answer": mean([r.get("tt_answer") for r in rs]), "tps": mean([r.get("tps") for r in rs])}
            time.sleep(1.2); res["short"]["gpu"] = smp.window([(r["start"], r["end"]) for r in rs if "start" in r])
        if "solo" in a.phases:  # 1人で長めに書かせる(書く速さと消費電力を安定して測る)
            rs = [await ask(s, a, f"（{i}）日本の四季について、くわしく長い文章を書いてください。", 1500, True) for i in range(a.runs)]
            res["solo"] = {"runs": rs, "ttft": mean([r.get("ttft") for r in rs]), "tps": mean([r.get("tps") for r in rs])}
            time.sleep(1.2); res["solo"]["gpu"] = smp.window([(r["start"], r["end"]) for r in rs if "start" in r])
        if "long" in a.phases:
            tok = Tokenizer.from_file(os.path.join(a.model_dir, "tokenizer.json")); ids = tok.encode(open(a.text, encoding="utf-8").read(), add_special_tokens=False).ids
            assert len(ids) >= a.long_tokens, f"text has only {len(ids)} tokens"
            doc = tok.decode(ids[:a.long_tokens]); rs = []
            for i in range(a.runs):
                rs.append(await ask(s, a, f"資料番号{i}-{int(time.time())}\n\n{doc}\n\n上の資料の内容を、3行でまとめてください。", 200))
            res["long"] = {"runs": rs, "ttft": mean([r.get("ttft") for r in rs]), "tps": mean([r.get("tps") for r in rs]),
                           "prefill_tps": mean([r["prompt_tokens"] / r["ttft"] for r in rs if r.get("ttft")])}
            time.sleep(1.2); res["long"]["gpu"] = smp.window([(r["start"], r["end"]) for r in rs if "start" in r])
        if "multi" in a.phases:
            res["multi"] = {}
            for n in [int(x) for x in a.users.split(",")]:
                runs, spans = [], []
                for k in range(a.runs):
                    t0 = time.time(); p0 = time.perf_counter()
                    rs = await asyncio.gather(*[ask(s, a, f"（{k}-{i}）{TOPICS[i % len(TOPICS)]}を、くわしく書いてください。", 512, True) for i in range(n)])
                    w = time.perf_counter() - p0; spans.append((t0, time.time()))
                    runs.append({"wall": round(w, 2), "errors": sum("error" in r for r in rs), "total_tps": sum(r.get("completion_tokens", 0) for r in rs) / w,
                                 "per_user_tps": mean([r.get("tps") for r in rs]), "ttft_mean": mean([r.get("ttft") for r in rs])})
                time.sleep(1.2)
                res["multi"][n] = {"runs": runs, "total_tps": mean([r["total_tps"] for r in runs]), "per_user_tps": mean([r["per_user_tps"] for r in runs]),
                                   "ttft": mean([r["ttft_mean"] for r in runs]), "gpu": smp.window(spans)}
    smp.stop_ = True; time.sleep(1.2); smp.save()
    json.dump(res, open(a.out + ".json", "w"), ensure_ascii=False, indent=1)
    for k in ("loaded_idle", "short", "solo", "long"):
        if k in res: print(k, json.dumps({x: y for x, y in res[k].items() if x != "runs"}, ensure_ascii=False))
        if k in res and "runs" in res[k]: print("  runs:", [{x: (round(r[x], 3) if isinstance(r.get(x), float) else r.get(x)) for x in ("ttft", "tt_answer", "tps", "prompt_tokens", "completion_tokens", "error", "body") if r.get(x) is not None} for r in res[k]["runs"]])
    for n, m in res.get("multi", {}).items(): print("multi", n, json.dumps({x: y for x, y in m.items() if x != "runs"})); print("  runs:", [(round(r["total_tps"], 1), r["errors"]) for r in m["runs"]])
asyncio.run(main())
