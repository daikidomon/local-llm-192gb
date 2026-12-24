#!/bin/bash
# vLLM を起動し、質問を受けられるようになるまで待つ。好きなモデルに使える。
# usage: scripts/serve.sh 名前 モデルのフォルダ [vLLM のオプション...]
#   環境変数: GPUS（既定 0,1）, PORT（既定 8100）, COLD=1（ディスクキャッシュを外して、電源を入れた直後と同じ条件で読み込む）
. "$(dirname "$0")/env.sh"
L=$1; M=$2; shift 2; PORT=${PORT:-8100}; rm -f "$LOGS/$L.ready"
[ -f "$M/config.json" ] || { echo "モデルがありません: $M（先に scripts/download.sh）"; exit 1; }
curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { echo "ポート $PORT では、もう何かが動いています"; exit 1; }
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1} HF_HUB_OFFLINE=1
if [ -n "${COLD:-}" ]; then python - "$M" <<'P'
import os, sys, glob
for f in glob.glob(sys.argv[1] + "/*.safetensors"):
    fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
P
fi
s=$(date +%s.%N); echo "CMD vllm serve $M --port $PORT $*" > "$LOGS/$L.log"
setsid nohup vllm serve "$M" --served-model-name m --host 127.0.0.1 --port "$PORT" --no-enable-prefix-caching "$@" >> "$LOGS/$L.log" 2>&1 < /dev/null &
echo $! > "$LOGS/$L.pid"
while ! curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
  sleep 0.5; kill -0 "$(cat "$LOGS/$L.pid")" 2>/dev/null || { echo "起動に失敗しました。ログ: $LOGS/$L.log"; grep -E "Error|insufficient|out of memory" "$LOGS/$L.log" | cut -c1-240 | sort -u | tail -5; exit 1; }
done
awk -v a="$(date +%s.%N)" -v b="$s" 'BEGIN { printf "%.1f 秒で起動\n", a - b }' | tee "$LOGS/$L.ready"
