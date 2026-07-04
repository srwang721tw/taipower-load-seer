#!/usr/bin/env bash
# Launches the MLflow UI against this project's local SQLite tracking store.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv run mlflow ui --backend-store-uri "${MLFLOW_TRACKING_URI:-sqlite:///mlruns/mlflow.db}"
