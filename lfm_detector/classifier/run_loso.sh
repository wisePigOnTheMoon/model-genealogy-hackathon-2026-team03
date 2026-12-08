#!/bin/bash
# The 9 leave-one-student-out folds, spread over GPUs (each GPU runs its folds in turn),
# then the all-public model that scores the private students.
#   GPUS="0 1 2 3" PYTHON=python bash lfm_detector/classifier/run_loso.sh [extra train_loso args]
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python}
read -r -a G <<< "${GPUS:-0 1 2 3}"
F=(f1321ca9 fc7a68f0 d3b3835d 1332faaf d0f25bd6 378bfb1c 5ea7dcfd 397bf05a fe289b95)
mkdir -p lfm_detector/work/logs
for gi in "${!G[@]}"; do
  (
    for ((fi = gi; fi < ${#F[@]}; fi += ${#G[@]})); do
      CUDA_VISIBLE_DEVICES=${G[$gi]} "$PYTHON" -m lfm_detector.classifier.train_loso \
        --holdout "${F[$fi]}" "$@" > "lfm_detector/work/logs/loso_${F[$fi]}.log" 2>&1
    done
  ) &
done
wait
CUDA_VISIBLE_DEVICES=${G[0]} "$PYTHON" -m lfm_detector.classifier.train_loso \
  --holdout all "$@" > lfm_detector/work/logs/loso_all.log 2>&1
echo ALL_DONE
