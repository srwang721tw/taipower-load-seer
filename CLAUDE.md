# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Always use `uv` — never a manually managed venv or system Python:

```bash
uv sync --extra cpu --extra dev   # CPU-only demo/dev environment (this is what CI/tests run against)
uv sync --extra gpu --extra dev   # adds neuralforecast/timesfm/uni2ts for GPU-tier models
```

Python is pinned to 3.11 via `.python-version`; `uv` manages this regardless of system Python.

## Common commands

| Task | Command |
|------|---------|
| Generate synthetic demo data | `uv run load-seer generate-synthetic` |
| Train a model | `uv run load-seer train --config configs/experiments/demo_wind_chronos.yaml` |
| Tune hyperparameters only | `uv run load-seer tune --config configs/experiments/demo_steel_patchtst.yaml` |
| Re-evaluate a trained run | `uv run load-seer evaluate --config <experiment.yaml> --run-id <id>` |
| Forecast into the future | `uv run load-seer predict --config <experiment.yaml> --run-id <id> --horizon 24` |
| Run the whole demo in one shot | `bash scripts/run_demo.sh` |
| Run tests | `uv run pytest` |
| Run one test file | `uv run pytest tests/unit/test_metrics.py -v` |
| Lint | `uv run ruff check .` |
| Type-check | `uv run mypy src/` |
| Launch the MLflow UI | `bash scripts/mlflow_ui.sh` (or `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`) |

All commands must be run from the project root (config paths like `configs/exogenous/*.yaml` are resolved relative to CWD).

## Architecture

The package is `src/load_seer/`. Four decoupled concerns compose into one pipeline:

1. **Target series** (`schemas/target.py`, `data/loaders.py`) — a timestamp + value series with metadata (region, energy-type-or-industry, unit). Loaded either by fabricating it (`source: synthetic`, via `data/synthetic/`) or reading a file (`source: file`).

2. **Exogenous connector pool** (`connectors/`) — nine first-class categories (weather, marine, air quality, calendar/holidays, macroeconomic, energy price, grid-system, solar irradiance, typhoon), each behind the `ExogenousConnector` ABC (`fetch_historical`, `fetch_forecast`, `variable_names`). Every connector ships a synthetic backend by default; a `backend="live"` path is stubbed (raises `NotImplementedError`) until a real API is wired up. Degree-days (HDD/CDD) are **not** a connector — they're derived from weather's temperature in `features/degree_days.py`.

3. **Exogenous providers** (`exogenous_provider/`) — the answer to "the model needs future X but the future hasn't happened yet." One ABC (`ExogenousProvider.get(...)`), four backends: `GroundTruthProvider` (backtest/train/val/test only), `ForecastAPIProvider`, `AuxiliaryModelProvider`, `ClimatologyProvider` (all three real-inference-only). `factory.CompositeProvider` dispatches per-variable to whichever backend a config selects.

4. **Feature engineering** (`features/pipeline.py`) — `FeatureEngineeringPipeline.build_features(region, start, end, mode, exogenous_source, as_of)` is the **single** entry point used by training, evaluation, and prediction. **Invariant: this method must never branch on `mode`.** `mode` is informational only; the only thing that changes between backtest and inference is which `exogenous_source` instance the caller passes in. Per-target variable selection, weighting, and normalization (`features/selection.py`, `features/normalization.py`) are what let the same exogenous variable (e.g. temperature) matter differently for different targets — see `configs/experiments/demo_semiconductor_chronos.yaml` (weight 0.3) vs. `demo_steel_chronos.yaml` (weight 1.0).

5. **Model adapters** (`models/`) — one ABC (`ForecastModelAdapter`: `fit`, `predict`, `predict_quantiles`, `save`, `load`, `get_params`), five adapters: `chronos_bolt` (CPU, zero-shot — the only one this environment can actually run end-to-end), `timesfm`/`moirai_moe` (GPU, zero-shot), `patchtst`/`informer` (GPU, trainable, sharing `_neuralforecast_common.NeuralForecastAdapterBase`). GPU-tier adapters lazy-import their heavy deps inside methods, not at module level, so `MODEL_REGISTRY` stays importable without the `gpu` extra installed.

6. **Pipeline orchestration** (`pipeline/`):
   - `splitting.py` — chronological-only split (`chronological_holdout` or `walk_forward`); auto-derives `train_end`/`val_end` from `horizon` when unset (so synthetic-demo configs work regardless of when "now" is).
   - `train.py` — load → feature-engineer (backtest, `GroundTruthProvider`) → split → tune → fit → evaluate → persist (model + `TargetScaler` + `ExogenousNormalizer` + optional `AuxiliaryModelProvider`, all under `artifacts/<experiment_name>/<run_id>/`) → log to MLflow.
   - `tune.py` — Optuna, nested MLflow runs per trial; skipped (not errored) when `requires_training = False`.
   - `evaluate.py` — `evaluate_forecast()` is the one scoring implementation shared by `train.py` (score right after fit) and `run_evaluation()` (reload a persisted run later).
   - `predict.py` — **never constructs a `GroundTruthProvider`**. Every exogenous value comes from `build_provider(experiment_config.exogenous_provider, ...)`; the target's own historical values are loaded directly (not through the exogenous machinery, since the target isn't an exogenous variable). Enforced by `tests/integration/test_predict_cli_no_ground_truth.py`.

7. **Metrics** (`metrics/forecasting_metrics.py`) — MASE is primary (scale-free, robust to zero actuals, comparable across MW-generation vs. MWh-consumption targets); RMSE/MAPE/sMAPE are secondary.

8. **CLI** (`cli/`) — Typer app, `load-seer` entry point registered via `[project.scripts]`.

## Key constraints

- Chronological split only — `SplitConfig` has no `shuffle` field; leakage-by-misconfiguration is structurally impossible.
- `TargetScaler`/`ExogenousNormalizer` are fit on the train split only, then reused unchanged for val/test/inference.
- MASE is the tuning objective (`TuningConfig.metric`).
- KISS / DRY / SOLID, Google-style docstrings, everything (code, comments, docs) in English.
- Connectors are synthetic-backed by design — no API keys are required to run tests or the demo. Live backends are intentionally stubbed (`NotImplementedError`) until a real integration is wired up.
- No serving/API layer — this is a training-pipeline + CLI scaffold, not a deployed service.
- `configs/` paths are always relative to the project root (`Path("configs")` in `pipeline/_shared.py`); run everything from the repo root.

## Adding a new exogenous connector

1. Subclass `ExogenousConnector` in `connectors/<name>.py`, implementing `variable_names`, `_fetch_historical_synthetic`, `_fetch_forecast_synthetic`.
2. Add a `fabricate_<name>` function to `data/synthetic/exogenous_series.py` for the synthetic backend.
3. Register it in `connectors/registry.py`'s `CONNECTOR_REGISTRY`.
4. Add an `ExogenousCategory` entry in `schemas/exogenous.py`.
5. Add `configs/exogenous/<name>_<region>.yaml` instances as needed.
6. Add it to `tests/unit/test_connectors_interface.py`'s parametrization (automatic via registry iteration — no per-connector test needed).

## Adding a new model adapter

1. Subclass `ForecastModelAdapter` in `models/<name>.py`. Lazy-import any heavy dependency inside methods, not at module level, if it belongs to the `gpu` extra.
2. Set `requires_training`/`supports_exogenous`/`tier` class attributes.
3. Register it in `models/registry.py`'s `MODEL_REGISTRY`.
4. Add `configs/models/<name>.yaml` with default hyperparameters.
5. If trainable and tunable, add `configs/search_spaces/<name>_search.yaml`.

## Adding a new target

1. Add a `TargetProfile` to `data/synthetic/target_profiles.py` with `exogenous_sensitivities` reflecting how this target should actually respond to each driver (this is what the differentiated-sensitivity tests check).
2. Add `configs/targets/<target_id>.yaml`.
3. Add `configs/exogenous/*.yaml` instances for any new (category, region) pairs it needs.
4. Compose a `configs/experiments/demo_<name>_<model>.yaml`.
