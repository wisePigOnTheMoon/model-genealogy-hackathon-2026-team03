#!/bin/bash
# 9 leave-one-student-out folds over GPUs 3,4,5,7 (each GPU runs its folds in sequence)
cd $(dirname $0)
TAG=${1:-}; shift; EXTRA="$@"
F=(f1321ca9 fc7a68f0 d3b3835d 1332faaf d0f25bd6 378bfb1c 5ea7dcfd 397bf05a fe289b95)
G=(3 4 5 7)
for gi in 0 1 2 3; do
  ( for fi in $(seq $gi 4 8); do
      CUDA_VISIBLE_DEVICES=${G[$gi]} ~/kevin/vllm-tf525/bin/python train_loso.py --holdout ${F[$fi]} --tag "$TAG" $EXTRA > log_loso${TAG}_${F[$fi]}.log 2>&1
    done ) &
done
wait
echo ALL_DONE
