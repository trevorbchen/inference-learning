#!/bin/bash
# Prints one line per GPU that is TRULY free on this machine, and nothing for busy ones.
# Free means: no compute process on it, under 1 GiB of memory used, utilization under 5%,
# and it stayed that way for 3 samples taken 8 seconds apart. Also requires 15 GiB of free disk.
need_disk_gb=15
free_gb=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
if [ "${free_gb:-0}" -lt "$need_disk_gb" ]; then echo "DISK_LOW ${free_gb}G"; exit 3; fi
declare -A ok
for s in 1 2 3; do
  while IFS=, read -r idx mem util; do
    idx=$(echo $idx); mem=$(echo $mem | tr -dc 0-9); util=$(echo $util | tr -dc 0-9)
    procs=$(nvidia-smi -i "$idx" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    if [ "$procs" -eq 0 ] && [ "$mem" -lt 1024 ] && [ "$util" -lt 5 ]; then ok[$idx]=$(( ${ok[$idx]:-0} + 1 )); fi
  done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
  [ $s -lt 3 ] && sleep 8
done
for idx in "${!ok[@]}"; do [ "${ok[$idx]}" -eq 3 ] && echo "FREE_GPU $idx"; done | sort
