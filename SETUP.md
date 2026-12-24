# 手順書：Ubuntu にドライバ・CUDA・vLLM を入れて、モデルを動かす

2026年12月に、RTX PRO 6000 Blackwell Max-Q 2枚と Ubuntu 24.04 で行った手順です。

ポイントは3つです。

1. **Blackwell 世代のGPUは、オープン版のドライバが必要。** 従来版（proprietary）のドライバでは動きません。
2. **CUDA は 12.8 以降が必要。** ここでは、ドライバに合わせて 13.0 を使います。
3. **vLLM は専用の環境に分けて入れる。** ほかの環境を壊さずにやり直せます。

## 用意するもの

- Ubuntu 24.04、空き容量は約400GB（モデル3つで約360GB。`gptoss` だけなら約65GB）
- [uv](https://docs.astral.sh/uv/getting-started/installation/)（Python の環境を作る）
- [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)（CUDA ツールキットを、システムと別の場所に入れる）

## 1. ドライバ

```bash
sudo apt update
sudo ubuntu-drivers list --gpgpu                  # 入れられるドライバの一覧
sudo apt install nvidia-driver-580-server-open    # 最後の -open がオープン版
```

**セキュアブートが有効なとき**は、途中でパスワードを決めるように言われます。再起動すると青い画面（MOK management）が出るので、`Enroll MOK` → `Continue` → `Yes` と進み、決めたパスワードを入れて再起動します。ここを飛ばすと、ドライバが読み込まれません。

再起動したら確認します。

```bash
nvidia-smi                           # GPU が2枚、メモリがそれぞれ 96GB くらいと出ればOK
cat /proc/driver/nvidia/version      # 「Open Kernel Module」と出ればオープン版
```

`nvidia-smi` の右上の CUDA Version は、そのドライバで使える CUDA の上限です。580 では 13.0 です。

## 2. CUDA と vLLM

`scripts/setup.sh` が、次の3つをこのフォルダの中に入れます。

```bash
# CUDA ツールキット
micromamba create -y -p ./cuda-13.0 -c conda-forge cuda-toolkit=13.0.2
# vLLM の専用環境
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cu130 "vllm==0.34.0"
# 長い文章（青空文庫『吾輩は猫である』）を text/neko.txt に作る
```

**`--torch-backend cu130` は省かないでください。** `auto` にすると CUDA 13.2 用の PyTorch が選ばれ、ドライバの上限（13.0）より新しくなります。

測定とまったく同じ版でそろえたいときは、最後に `uv pip install --python .venv/bin/python --torch-backend cu130 -r requirements.lock.txt` を実行します。

### ハマったところ：最新の vLLM 0.35.0 が動かない

最初に入れた vLLM 0.35.0 は CUDA 13.2 向けで、ドライバ 580（CUDA 13.0 まで）では起動の途中で止まりました。

```
torch.AcceleratorError: CUDA error: the provided PTX was compiled with an unsupported toolchain.
```

1つ前の 0.34.0 の CUDA 13.0 版にすると、標準の設定で動きました。
0.35.0 のままでも、計算の部品を別のものに替えると起動はしました（gpt-oss は `--moe-backend triton`、Qwen は `--attention-backend FLASHINFER`）。[results/raw/vllm-0.35.0](results/raw/vllm-0.35.0) は、その設定での測定です。

## 3. GPU どうしが直接やり取りできるか（P2P）

NVIDIA の [cuda-samples](https://github.com/NVIDIA/cuda-samples) にある `p2pBandwidthLatencyTest` で確かめます。

```bash
. scripts/env.sh       # nvcc に PATH を通す
git clone --depth 1 -b v13.0 https://github.com/NVIDIA/cuda-samples.git
cd cuda-samples/Samples/5_Domain_Specific/p2pBandwidthLatencyTest
nvcc -I ../../../Common p2pBandwidthLatencyTest.cu -o p2pBandwidthLatencyTest && ./p2pBandwidthLatencyTest
```

`Device=0 CAN Access Peer Device=1` と出れば、直接やり取りできます。測定では、片方向で P2P ありが 53.4GB/s、なしが 33.6GB/s でした。

## 4. モデルを落として起動する

どれも公開モデルなので、Hugging Face のトークンは要りません。

```bash
scripts/download.sh gptoss
scripts/start.sh gptoss      # 使えるようになるまで待ち、かかった秒数を出す
scripts/stop.sh gptoss
```

`start.sh` が付けるオプションです（全部に `--no-enable-prefix-caching` も付きます。同じ文章を2回目に速く読む機能を切って、毎回同じ条件で測るためです）。

| モデル | オプション |
|---|---|
| `gptoss` | `--reasoning-parser openai_gptoss`（GPU 1枚） |
| `qwen` | `--tensor-parallel-size 2 --reasoning-parser qwen3 --language-model-only` |
| `deepseek` | `--tensor-parallel-size 2 --enable-expert-parallel --kv-cache-dtype fp8 --block-size 256 --attention-config '{"indexer_kv_dtype":"fp8"}' --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 --max-cudagraph-capture-size 24` |

- `--tensor-parallel-size 2` は、1つの計算を2枚で半分ずつ受け持つ分け方（テンソル並列）です。
- **DeepSeek の `--max-cudagraph-capture-size 24`** は、付けないと `attention workspace insufficient for resolved plan` で起動に失敗しました。128 と 48 でも失敗し、24 で動きました。
- DeepSeek の読み込みは約1分40秒でした。初回だけ、準備の計算でさらに5分ほどかかります。

## 5. 測る

```bash
scripts/measure.sh gptoss        # qwen / deepseek も同じ
```

測るのは次の4つです。

1. 1人が短い質問をしたとき：最初の1文字までの時間と、書く速さ
2. 約10万トークンの長い資料を読ませたとき：最初の1文字までの時間
3. 10人で同時に使ったとき：全体で1秒に何トークン出せるか
4. VRAM の使用量（1秒ごとに記録）

最後に、モデルごとの上限に近い長さの文章を読ませて、途中に埋めた合言葉を答えられるかも確かめます。

ほかのプログラムがGPUを使っていると、起動に失敗したり、数字が悪くなったりします。先に `nvidia-smi` で、2枚とも空いていることを確認してください。

## うまくいかないとき

| 症状 | 見るところ |
|---|---|
| `nvidia-smi` が「通信できない」と言う | セキュアブートの鍵の登録（手順1）を飛ばしていないか |
| `nvidia-smi` に GPU が出ない | ドライバの名前の最後が `-open` か |
| `unsupported toolchain` で止まる | PyTorch が cu130 か（`.venv/bin/python -c "import torch; print(torch.__version__)"`） |
| `attention workspace insufficient` で止まる | `--max-cudagraph-capture-size` を小さくする |
| メモリ不足で起動しない | ほかのプログラムがGPUを使っていないか |

起動のログは `logs/` に残ります。

## 参考

- [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)（オープン版のドライバ）
- [NVIDIA/cuda-samples](https://github.com/NVIDIA/cuda-samples)
- [vLLM のドキュメント](https://docs.vllm.ai/)
- モデル：[openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b)、[Qwen/Qwen3.5-122B-A10B-FP8](https://huggingface.co/Qwen/Qwen3.5-122B-A10B-FP8)、[deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)
