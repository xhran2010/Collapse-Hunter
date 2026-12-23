#!/usr/bin/env bash
# Run value-channel and attention-component ablations on a chosen dataset.
set -euo pipefail

DATASET="${1:-ijcai}"
DEVICE="${2:-cuda:0}"
SEED="${3:-42}"

EXPS=(
  svan
  hstu
  linear_v
  v_i2i
  v_i2a
  v_a2a
  svan_relu
  svan_gelu
  hstu_relu
  hstu_gelu
  linear_qk
  no_gating
)

for exp in "${EXPS[@]}"; do
  echo "=== Running ${exp} on ${DATASET} (seed=${SEED}) ==="
  python main_ranking.py \
    dataset="${DATASET}" \
    +exp="${exp}" \
    seed="${SEED}" \
    device="${DEVICE}"
done
