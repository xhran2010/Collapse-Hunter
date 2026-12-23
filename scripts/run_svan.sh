#!/usr/bin/env bash
# Reproduce SVAN and HSTU main ranking results across IJCAI, Retail, and KuaiSAR (3 seeds).
set -euo pipefail

DEVICE="${1:-cuda:0}"
SEEDS=(42 75 1989)
DATASETS=(ijcai retail kuaisar)

for dataset in "${DATASETS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "=== Running SVAN on ${dataset} (seed=${seed}) ==="
    python main_ranking.py \
      dataset="${dataset}" \
      +exp=svan \
      seed="${seed}" \
      device="${DEVICE}"

    echo "=== Running HSTU on ${dataset} (seed=${seed}) ==="
    python main_ranking.py \
      dataset="${dataset}" \
      +exp=hstu \
      seed="${seed}" \
      device="${DEVICE}"
  done
done
