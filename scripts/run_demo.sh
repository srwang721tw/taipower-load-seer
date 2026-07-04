#!/usr/bin/env bash
# Runs the full load-seer demo end-to-end: generate synthetic data, train,
# evaluate, and predict, using the CPU-only Chronos-Bolt experiment.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

EXPERIMENT="configs/experiments/demo_wind_chronos.yaml"

echo "==> Generating synthetic demo data"
uv run load-seer generate-synthetic --months 6

echo "==> Training"
TRAIN_OUTPUT=$(uv run load-seer train --config "$EXPERIMENT")
echo "$TRAIN_OUTPUT"
RUN_ID=$(echo "$TRAIN_OUTPUT" | sed -n 's/^Run ID: //p')

echo "==> Evaluating run $RUN_ID"
uv run load-seer evaluate --config "$EXPERIMENT" --run-id "$RUN_ID"

echo "==> Forecasting 24 steps ahead"
uv run load-seer predict --config "$EXPERIMENT" --run-id "$RUN_ID" --horizon 24
