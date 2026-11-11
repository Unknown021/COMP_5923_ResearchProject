#!/usr/bin/env bash
# One-time setup on the rented GPU box (Linux + NVIDIA driver + CUDA toolkit, e.g. a
# RunPod/Vast "pytorch" or "cuda devel" image). Run from the repo root:
#   bash rental/setup.sh
# Produces: /workspace/llama.cpp (b11936, CUDA), /workspace/models/*.gguf, .venv
set -euo pipefail

BUILD=b11936
WS=/workspace
MODELS=$WS/models
REPO=bartowski/Meta-Llama-3.1-8B-Instruct-GGUF
QUANTS=(Q8_0 Q6_K Q5_K_M Q4_K_M Q3_K_M)

export PATH="/usr/local/cuda/bin:$PATH"   # RunPod images ship nvcc here without adding it to PATH
command -v nvcc >/dev/null || { echo "nvcc not found: use an image with the CUDA toolkit (devel)"; exit 1; }
mkdir -p logs
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; nvcc --version | tail -2; } \
  | tee logs/rental_env.txt

# llama.cpp at the same release tag as the pilot
if [ ! -x "$WS/llama.cpp/build/bin/llama-server" ]; then
  git clone --depth 1 --branch "$BUILD" https://github.com/ggml-org/llama.cpp "$WS/llama.cpp"
  cmake -S "$WS/llama.cpp" -B "$WS/llama.cpp/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_CURL=OFF
  cmake --build "$WS/llama.cpp/build" --target llama-server -j "$(nproc)"
fi
"$WS/llama.cpp/build/bin/llama-server" --version 2>&1 | tee -a logs/rental_env.txt

# Python env for the pipeline (inference only needs requests + pyyaml)
python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt huggingface_hub

# Every quant from the one repo
mkdir -p "$MODELS"
for q in "${QUANTS[@]}"; do
  f="Meta-Llama-3.1-8B-Instruct-$q.gguf"
  [ -f "$MODELS/$f" ] || .venv/bin/hf download "$REPO" "$f" --local-dir "$MODELS"
done
(cd "$MODELS" && sha256sum *.gguf | tee SHA256SUMS)
df -h "$WS" | tail -1
echo "setup done"
