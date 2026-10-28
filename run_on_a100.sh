#!/bin/bash
# Runs the benchmark on ONE truly free A100. Refuses to start otherwise.
# Usage: ./run_on_a100.sh <host> <gpu_index> [extra bench.py args]
# Footprint: ~1 MB of code, a ~2.2 GB model cache that is deleted afterwards. No installs.
set -e
host=$1; gpu=$2; shift 2
free=$(ssh.exe -o BatchMode=yes $host 'bash -s' < free_gpus.sh | tr -d '\r')
echo "$free" | grep -qx "FREE_GPU $gpu" || { echo "GPU $gpu on $host is not free right now. Not running."; echo "$free"; exit 2; }
d=inference_engine_run
ssh.exe -o BatchMode=yes $host "mkdir -p ~/$d/results"
ssh.exe -o BatchMode=yes $host "cd ~/$d && [ -d deps ] || python3 -m pip install -q --no-deps --target deps \"pillow>=10\" >/dev/null 2>&1"
ssh.exe -o BatchMode=yes $host "rm -f ~/$d/kernels.py"
scp.exe -q engine.py fused_kernels.py bench.py $host:~/$d/
ssh.exe -o BatchMode=yes $host "nvidia-smi -i $gpu --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader > ~/$d/results/gpu_before.txt"
ssh.exe -o BatchMode=yes $host "cd ~/$d && PYTHONPATH=\$HOME/$d/deps CUDA_VISIBLE_DEVICES=$gpu HF_HOME=\$HOME/$d/hf python3 bench.py --out results/a100_gpu$gpu.json $* 2>&1 | tail -40"
ssh.exe -o BatchMode=yes $host "nvidia-smi -i $gpu --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader > ~/$d/results/gpu_after.txt; nvidia-smi -i $gpu --query-compute-apps=pid --format=csv,noheader >> ~/$d/results/gpu_after.txt"
scp.exe -q "$host:~/$d/results/*" results/ 
ssh.exe -o BatchMode=yes $host "rm -rf ~/$d/hf ~/$d/deps ~/$d/__pycache__"      # give the disk back
echo "done. Results are in results/. Remote scratch model cache removed; code and result files remain in ~/$d"
