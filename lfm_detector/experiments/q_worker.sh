#!/bin/bash
# Pull train_loso_q.py jobs (one command line each) from work/q_jobs.txt and run them on
# GPU $1 until the queue is empty or the GPU is taken by someone else.
#   PYTHON=python bash lfm_detector/experiments/q_worker.sh 3
set -uo pipefail
G=$1
cd "$(dirname "$0")/../work"
while true; do
  M=$(nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$M" -gt 2000 ]; then echo "GPU $G busy (${M}MiB), stopping"; exit; fi
  J=$(flock q.lock bash -c "head -1 q_jobs.txt; sed -i 1d q_jobs.txt")
  [ -z "$J" ] && { echo "GPU $G queue empty"; exit; }
  T=$(echo "$J" | sed "s/.*--tag //"); H=$(echo "$J" | sed "s/.*--holdout \([^ ]*\).*/\1/")
  echo "$(date -u +%H:%M:%S) GPU $G start $T $H"
  # shellcheck disable=SC2086  # $J is a whole argument list
  (cd ../.. && CUDA_VISIBLE_DEVICES=$G "${PYTHON:-python}" -m lfm_detector.experiments.train_loso_q $J) > "log_q_${T}_${H}.log" 2>&1
  echo "$(date -u +%H:%M:%S) GPU $G end $T $H rc=$?"
done
