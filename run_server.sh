#!/bin/bash
# run_server.sh - Launch vLLM server on dual RTX GPUs (RTX 5060 Ti + RTX 4060 Ti 16GB) based on selected config

# Exit immediately if any command fails
set -e

# Change directory to the server root
cd "$(dirname "$0")"

# Activate the Python 3.12 virtual environment
source venv/bin/activate

# Point CUDA_HOME and PATH to the virtual environment's internal nvidia/cu13 package
# containing the nvcc compiler and necessary headers for JIT compilation.
export CUDA_HOME="/home/nicolas/vllm-server/venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"

# Define your secure custom API key here
export VLLM_API_KEY="sk-qwen-dual-gpu-secure-2026"

# Ensure any orphaned vLLM worker processes are cleared before launching
pkill -9 -f "vllm.entrypoints" || true
pkill -9 -f "multiprocessing.spawn" || true
pkill -9 -f "Worker_TP" || true
pkill -9 -f "APIServer" || true
sleep 1

# Run our dynamic launch helper to evaluate the correct startup command(s)
eval "$(node launch_vllm.js)"
