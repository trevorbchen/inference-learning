#!/bin/bash
# Polls ml-login7 every 5 min (read-only); when a GPU is truly free, runs run_kernels_on_a100.sh once, then exits.
cd "$(dirname "$0")"
end=$(( $(date +%s) + 21600 ))
while [ $(date +%s) -lt $end ]; do
  g=$(ssh.exe -o BatchMode=yes ml-login7.caltech.edu 'bash -s' < free_gpus.sh 2>/dev/null | tr -d '\r' | head -1)
  case "$g" in FREE_GPU*) echo "$(date +%T) $g"; ./run_kernels_on_a100.sh ml-login7.caltech.edu ${g#FREE_GPU }; exit $?;; esac
  echo "$(date +%T) none ($g)" >> results/watch_kernels.log
  sleep 300
done
echo "gave up after 6h"
