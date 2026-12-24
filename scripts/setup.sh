#!/bin/bash
# CUDA ツールキット・vLLM・長い文章を、このフォルダの中に入れる（ドライバは SETUP.md の 1 を先に）。
# usage: scripts/setup.sh          必要なもの: uv, micromamba, curl
set -euo pipefail
. "$(dirname "$0")/env.sh"
for c in uv micromamba curl; do command -v $c >/dev/null || { echo "$c がありません。SETUP.md の「用意するもの」を見てください"; exit 1; }; done

# 1. CUDA 13.0 ツールキット。システムには入れない
[ -x "$CUDA_HOME/bin/nvcc" ] || micromamba create -y -p "$CUDA_HOME" -c conda-forge cuda-toolkit=13.0.2

# 2. vLLM の専用環境。cu130 を指定する（auto だと CUDA 13.2 用が選ばれた）
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" --torch-backend cu130 "vllm==0.34.0"

# 3. 長い文章（青空文庫『吾輩は猫である』）
if [ ! -s "$TEXT" ]; then
  mkdir -p "$(dirname "$TEXT")"; Z=$(dirname "$TEXT")/789_ruby_5639.zip
  curl -fsSL -o "$Z" https://www.aozora.gr.jp/cards/000148/files/789_ruby_5639.zip
  "$VENV/bin/python" "$ROOT/scripts/get_text.py" "$Z" "$TEXT"
fi
nvcc --version | tail -2
"$VENV/bin/python" -c 'import torch, vllm; print("vLLM", vllm.__version__, "/ torch", torch.__version__, "/ GPU", torch.cuda.device_count(), "枚")'
