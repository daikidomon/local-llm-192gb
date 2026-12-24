#!/bin/bash
# 2枚の間の通信が、書く速さにどれだけ効くか。P2P あり（標準）と、P2P なし（メインメモリ経由の遅い道）で同じ測定をする。
# usage: scripts/p2p_compare.sh [qwen|gptoss]
set -euo pipefail
. "$(dirname "$0")/env.sh"
k=${1:-qwen}; model "$k"; P=$ROOT/scripts; export GPUS=0,1; o=(); [ $k = gptoss ] && o=(--tensor-parallel-size 2)
run() { n=$1; shift; echo "##### $n"; NAME=$n bash "$P/start.sh" $k "$@"
  python "$P/bench.py" "$MODEL_DIR" "$OUT/$n" --url "http://127.0.0.1:${PORT:-8100}" --text "$TEXT" --phases solo,long,multi --users 10 --runs 2 || true; bash "$P/stop.sh" $n >/dev/null; sleep 3; }
run ${k}_p2p ${o[@]+"${o[@]}"}
export NCCL_P2P_DISABLE=1
run ${k}_nop2p ${o[@]+"${o[@]}"} --disable-custom-all-reduce
