#!/bin/bash
# モデルをダウンロードする（どれも公開モデルなので、トークンは不要）。
# usage: scripts/download.sh [gptoss] [qwen] [deepseek]     何も付けなければ3つ全部（約360GB）
set -euo pipefail
. "$(dirname "$0")/env.sh"
for m in "${@:-gptoss qwen deepseek}"; do for k in $m; do
  model $k; x=(); [ $k = gptoss ] && x=(--exclude "original/*" --exclude "metal/*")   # 同じ重みの別形式は落とさない
  echo "$REPO → $HF_HOME"; hf download "$REPO" --revision "$REV" ${x[@]+"${x[@]}"}
done; done
