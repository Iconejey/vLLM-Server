#!/bin/bash
# run_server.sh - Launch vLLM server on dual RTX GPUs (RTX 5060 Ti + RTX 4060 Ti 16GB)

# Exit immediately if any command fails
set -e

# Change directory to the server root
cd "$(dirname "$0")"

# Activate the Python 3.12 virtual environment
source venv/bin/activate

# 1. Critical configuration: enforce consistent GPU ordering based on PCIe Bus IDs.
# This prevents NCCL or tensor parallel mismatch issues when using mixed GPU cards.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Point CUDA_HOME and PATH to the virtual environment's internal nvidia/cu13 package
# containing the nvcc compiler and necessary headers for JIT compilation.
export CUDA_HOME="/home/nicolas/vllm-server/venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"

# Define your secure custom API key here
export VLLM_API_KEY="sk-qwen-dual-gpu-secure-2026"

# 2. Set default model (can be overridden by passing an argument)
MODEL_NAME="${1:-QuantTrio/Qwen3.6-27B-AWQ}"

# 3. Print startup banner
echo "====================================================================="
echo " Starting local vLLM Server on Dual-GPUs (RTX 5060 Ti & 4060 Ti)"
echo " Model:             $MODEL_NAME"
echo " Context Window:    32,768 (32k) - Hybrid Mode"
echo " Tensor Parallel:   2 (Distributed across both GPUs)"
echo " KV Cache Format:   FP8 (Optimized Memory)"
echo " API Endpoint:      http://0.0.0.0:8000/v1"
echo "====================================================================="

# 4. Execute vLLM
# Using exec allows the systemd daemon or container manager to pass signals directly to python.
exec python3 -m vllm.entrypoints.openai.api_server \
    --enforce-eager \
    --model "$MODEL_NAME" \
    --tensor-parallel-size 2 \
    --max-model-len 32768 \
    --kv-cache-dtype fp8_e4m3 \
    --gpu-memory-utilization 0.85 \
    --port 8000 \
    --host 0.0.0.0 \
    --api-key "$VLLM_API_KEY" \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --no-disable-hybrid-kv-cache-manager \
    --attention-backend TRITON_ATTN \
    --enable-prefix-caching
