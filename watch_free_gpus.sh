#!/bin/bash
# Polls ml-login6 and ml-login7 (read-only) until a GPU is truly free. Writes results/free_gpu_found.txt and exits 0.
# Usage: ./watch_free_gpus.sh [max_hours] [poll_seconds]
max_h=${1:-10}; poll=${2:-300}
end=$(( $(date +%s) + max_h*3600 ))
mkdir -p results
while [ $(date +%s) -lt $end ]; do
  for h in ml-login7.caltech.edu ml-login6.caltech.edu; do
    out=$(timeout 90 ssh.exe -o BatchMode=yes -o ConnectTimeout=12 $h 'bash -s' < free_gpus.sh 2>&1 | tr -d '\r')
    echo "$(date +%H:%M:%S) $h: $(echo "$out" | tr '\n' ' ' | cut -c1-120)" >> results/watch.log
    if echo "$out" | grep -q FREE_GPU; then
      echo "$h $(echo "$out" | grep FREE_GPU | tr '\n' ' ')" > results/free_gpu_found.txt
      exit 0
    fi
  done
  sleep $poll
done
echo "no free GPU within ${max_h}h" > results/free_gpu_found.txt; exit 1
