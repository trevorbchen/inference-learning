#!/bin/bash
# Tests the Triton kernels and benchmarks the fused path on ONE truly free GPU. Refuses otherwise.
# Usage: ./run_kernels_on_a100.sh <host> <gpu_index>
# Footprint: ~0.5 GB (triton wheel in a throwaway dir inside ~/inference_engine_run), deleted afterwards.
set -e
host=$1; gpu=$2
free=$(ssh.exe -o BatchMode=yes $host 'bash -s' < free_gpus.sh | tr -d '\r')
echo "$free" | grep -qx "FREE_GPU $gpu" || { echo "GPU $gpu on $host is not free right now. Not running."; exit 2; }
d=inference_engine_run
ssh.exe -o BatchMode=yes $host "mkdir -p ~/$d/results ~/$d/deps"
ssh.exe -o BatchMode=yes $host "cd ~/$d && [ -d deps/PIL ] || python3 -m pip install -q --no-deps --target deps 'pillow>=10' >/dev/null 2>&1; [ -d deps/triton ] || python3 -m pip install -q --no-deps --target deps triton==3.3.0 2>&1 | tail -2"
scp.exe -q engine.py fused_kernels.py bench.py test_kernels.py test_fused_engine.py test_engine.py $host:~/$d/
R="cd ~/$d && PYTHONPATH=\$HOME/$d/deps CUDA_VISIBLE_DEVICES=$gpu HF_HOME=\$HOME/$d/hf TRITON_CACHE_DIR=\$HOME/$d/tritoncache"
ssh.exe -o BatchMode=yes $host "$R python3 test_kernels.py 2>&1 | tail -40" | tee results/kernel_tests_a100.txt
ssh.exe -o BatchMode=yes $host "$R python3 test_fused_engine.py 2>&1 | tail -20" | tee -a results/kernel_tests_a100.txt
ssh.exe -o BatchMode=yes $host "nvidia-smi -i $gpu --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader > ~/$d/results/gpu_before_fused.txt"
ssh.exe -o BatchMode=yes $host "$R python3 bench.py --fused --out results/a100_fused_gpu$gpu.json 2>&1 | grep -v transformers | tail -30"
scp.exe -q "$host:~/$d/results/a100_fused_gpu$gpu.json" results/ || true
ssh.exe -o BatchMode=yes $host "rm -rf ~/$d/deps ~/$d/hf ~/$d/tritoncache ~/$d/__pycache__"
echo "done; remote scratch removed"
