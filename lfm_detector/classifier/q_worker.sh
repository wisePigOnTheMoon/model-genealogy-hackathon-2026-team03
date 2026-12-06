#!/bin/bash
G=$1; cd /home/team03/kevin/lfm_detector
while true; do
  M=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$M" -gt 2000 ]; then echo "GPU $G busy (${M}MiB), stopping"; exit; fi
  J=$(flock q.lock bash -c "head -1 q_jobs.txt; sed -i 1d q_jobs.txt")
  [ -z "$J" ] && { echo "GPU $G queue empty"; exit; }
  T=$(echo $J | sed "s/.*--tag //"); H=$(echo $J | sed "s/.*--holdout \([^ ]*\).*/\1/")
  echo "$(date -u +%H:%M:%S) GPU $G start $T $H"
  CUDA_VISIBLE_DEVICES=$G /home/team03/kevin/vllm-tf525/bin/python $J > log_q_${T}_${H}.log 2>&1
  echo "$(date -u +%H:%M:%S) GPU $G end $T $H rc=$?"
done
