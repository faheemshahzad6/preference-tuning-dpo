#!/usr/bin/env bash
# Runs every stage in order and prints the wall-clock time of each.
set -euo pipefail
cd "$(dirname "$0")/.."
for stage in 01_data 02_baselines 03_train_reward_model 04_train_dpo 05_evaluate 06_make_tables; do
  start=$(date +%s)
  uv run python "scripts/${stage}.py"
  echo "stage ${stage} took $(( $(date +%s) - start )) s"
done
