#!/bin/bash
# 動画の3つのモデルを、測定と同じ設定で起動する。
# usage: scripts/start.sh gptoss|qwen|deepseek [追加のオプション...]
set -euo pipefail
. "$(dirname "$0")/env.sh"
k=${1:-}; model "$k"; shift
case $k in
  gptoss)   export GPUS=${GPUS:-0}; o=(--reasoning-parser openai_gptoss) ;;
  qwen)     o=(--tensor-parallel-size 2 --reasoning-parser qwen3 --language-model-only) ;;
  deepseek) o=(--tensor-parallel-size 2 --enable-expert-parallel --kv-cache-dtype fp8 --block-size 256 --attention-config '{"indexer_kv_dtype":"fp8"}'
               --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 --max-cudagraph-capture-size 24) ;;   # 24 の理由は SETUP.md の 4
esac
exec bash "$ROOT/scripts/serve.sh" "${NAME:-$k}" "$MODEL_DIR" "${o[@]}" "$@"
