#!/bin/bash
# 起動 → 同じ質問を3回 → 書く速さ・10万トークンの資料・10人同時 → 長い文章と合言葉 → 停止。結果は out/ に入る。
# usage: scripts/measure.sh gptoss|qwen|deepseek
set -euo pipefail
. "$(dirname "$0")/env.sh"
k=${1:-}; model "$k"; P=$ROOT/scripts; U=http://127.0.0.1:${PORT:-8100}; e='{}'
case $k in
  gptoss)   n=130000 ;;
  qwen)     n=260000; e='{"chat_template_kwargs":{"enable_thinking":false}}' ;;   # 質問と合言葉だけ思考オフ
  deepseek) n=260000,1000000 ;;
esac
COLD=1 bash "$P/start.sh" $k; trap 'bash "$P/stop.sh" $k' EXIT
python "$P/q.py" $U "$OUT/${k}_q.json" "$e"
python "$P/bench.py" "$MODEL_DIR" "$OUT/$k" --url $U --text "$TEXT" --phases solo,long,multi --users 10 --runs 3
python "$P/ctx.py" "$MODEL_DIR" --url $U --text "$TEXT" --tokens $n --extra "$e" | tee "$OUT/${k}_ctx.txt"
