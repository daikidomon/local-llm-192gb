# 置き場所の設定。各スクリプトの最初で読み込む。変えたいときは、同じ名前の環境変数を先に設定しておく。
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export VENV=${VENV:-$ROOT/.venv}                  # vLLM を入れる専用の環境
export CUDA_HOME=${CUDA_HOME:-$ROOT/cuda-13.0}    # CUDA ツールキット（nvcc など）
export HF_HOME=${HF_HOME:-$ROOT/hf}               # モデルの保存先（3つで約360GB）
export OUT=${OUT:-$ROOT/out}                      # 測定結果
export LOGS=${LOGS:-$ROOT/logs}                   # vLLM のログ
export TEXT=${TEXT:-$ROOT/text/neko.txt}          # 長い文章
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$ROOT/cache/flashinfer} VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$ROOT/cache/vllm}
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
export PATH=$VENV/bin:$CUDA_HOME/bin:$PATH
mkdir -p "$OUT" "$LOGS"

# 測定に使ったモデルと、そのときの版（コミット）
model() {
  case $1 in
    gptoss)   REPO=openai/gpt-oss-120b;                  REV=b5c939de8f754692c1647ca79fbf85e8c1e70f8a ;;
    qwen)     REPO=Qwen/Qwen3.5-122B-A10B-FP8;           REV=a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9 ;;
    deepseek) REPO=deepseek-ai/DeepSeek-V4-Flash-0731;   REV=7872f01b1d1fe23eabc4c98b48bffcef5a386062 ;;
    *) echo "モデルは gptoss / qwen / deepseek から選んでください" >&2; return 1 ;;
  esac
  MODEL_DIR=$HF_HOME/hub/models--${REPO/\//--}/snapshots/$REV
}
