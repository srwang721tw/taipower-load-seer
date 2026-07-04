# Taipower Load Seer

A config-driven time-series forecasting framework for Taiwan Power Company (Taipower) generation and consumption targets — regional/energy-type generation (e.g. Tainan wind, Changhua solar PV) and industry-sector consumption (e.g. Hsinchu semiconductor, Kaohsiung steel) — built around swappable foundation-model/transformer adapters and an exogenous-data abstraction that keeps backtesting and live inference on the same code path.

## Architecture

```mermaid
flowchart LR
    subgraph Data
        T[Target series<br/>timestamp + value]
        C[Exogenous connectors<br/>weather · marine · air quality · calendar<br/>macro · energy price · grid-system · solar irradiance · typhoon]
    end

    subgraph Providers["Exogenous providers (backtest vs. inference)"]
        GT[GroundTruthProvider<br/>train / val / test]
        FC["ForecastAPIProvider · AuxiliaryModelProvider<br/>ClimatologyProvider (live inference)"]
    end

    subgraph Features
        FE["FeatureEngineeringPipeline.build_features()<br/>mode-agnostic: same code, only the provider differs"]
    end

    subgraph Models["Model adapters (swappable via config)"]
        M1[Chronos-Bolt · CPU · zero-shot]
        M2[TimesFM · Moirai-MoE · GPU · zero-shot]
        M3[PatchTST · Informer · GPU · trainable]
    end

    C -->|fetch_historical| GT
    C -->|fetch_forecast| FC
    T --> FE
    GT --> FE
    FC --> FE
    FE --> M1 & M2 & M3
    M1 & M2 & M3 --> MLflow[(MLflow + Optuna)]
    M1 & M2 & M3 --> Predict[load-seer predict]
```

## Key design highlights

- **The same exogenous variable matters differently for different targets.** Regional temperature barely moves a climate-controlled semiconductor fab's load, but drives a steel plant's cooling load hard. `configs/experiments/*.yaml` expresses this directly: each target has its own per-variable `weight` and `normalization`, not a one-size-fits-all join — compare `demo_semiconductor_chronos.yaml` (temperature weight `0.3`) with `demo_steel_chronos.yaml` (temperature weight `1.0`).
- **You never know the future's exogenous variables at real inference time.** Training/validation/test always have complete `X` and `y`; a live forecast has neither. The `ExogenousProvider` abstraction solves this with three interchangeable backends — a live forecast API, an auxiliary per-variable forecasting model, or a seasonal-climatology fallback — selected per variable in config. Critically, `FeatureEngineeringPipeline.build_features()` is the *same function* in both cases; only the provider instance passed in changes, which is what guarantees no train/serve skew.
- **Swappable model adapters, CPU and GPU tiers.** One `ForecastModelAdapter` interface covers zero-shot foundation models (Chronos-Bolt, TimesFM, Moirai-MoE) and trainable transformers (PatchTST, Informer) — pick a model by changing one config field.

## Quickstart

```bash
uv sync --extra cpu --extra dev          # or --extra gpu for TimesFM/Moirai-MoE/PatchTST/Informer
uv run load-seer generate-synthetic      # fabricate demo target + exogenous data
uv run load-seer train --config configs/experiments/demo_wind_chronos.yaml
uv run load-seer evaluate --config configs/experiments/demo_wind_chronos.yaml --run-id <run-id>
uv run load-seer predict --config configs/experiments/demo_wind_chronos.yaml --run-id <run-id> --horizon 24
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Or run the whole thing in one shot: `bash scripts/run_demo.sh`.

## Directory overview

```
configs/            YAML: targets, exogenous connector instances, models, experiments, Optuna search spaces
data/                raw / external / synthetic / processed (all gitignored — regenerate via the CLI)
src/load_seer/
  schemas/           Pydantic models: target, exogenous, config, forecast
  connectors/        one ExogenousConnector per category (synthetic backend + stubbed live backend)
  exogenous_provider/  GroundTruthProvider, ForecastAPIProvider, AuxiliaryModelProvider, ClimatologyProvider
  data/synthetic/    synthetic target + exogenous data generator
  features/          mode-agnostic feature engineering, normalization, calendar/degree-day features
  models/            ForecastModelAdapter + 5 adapters (chronos_bolt, timesfm, moirai_moe, patchtst, informer)
  pipeline/          splitting, train, tune, evaluate, predict
  metrics/           MASE / RMSE / MAPE / sMAPE
  tracking/          MLflow helpers
  cli/               `load-seer` Typer CLI
tests/               unit + integration (interface conformance, leakage, mode parity, full pipeline run)
```

## Supported models

| Adapter | Tier | Type | Package |
|---|---|---|---|
| `chronos_bolt` | CPU | Zero-shot foundation model | `chronos-forecasting` |
| `timesfm` | GPU | Zero-shot foundation model | `timesfm` |
| `moirai_moe` | GPU | Zero-shot foundation model (MoE) | `uni2ts` |
| `patchtst` | GPU | Trainable transformer | `neuralforecast` |
| `informer` | GPU | Trainable transformer | `neuralforecast` |

Only `chronos_bolt` runs without the `gpu` extra; it's what the test suite and `scripts/run_demo.sh` exercise end-to-end.

## Evaluation methodology

**MASE** (Mean Absolute Scaled Error) is the primary metric: it's scale-free and robust to zero actuals (a real risk for e.g. nighttime solar generation), which matters when comparing across differently-scaled targets (MW generation vs. MWh consumption) and is what hyperparameter tuning optimizes for. RMSE, MAPE, and sMAPE are reported alongside it as secondary diagnostics.

## Out of scope

This is a training-pipeline-and-CLI scaffold, not a deployed service: there is no serving/API layer, and no live-API credentials are wired up — every exogenous connector ships a synthetic backend by default, with a `NotImplementedError`-stubbed live path ready for a real integration.

## License

MIT — see [LICENSE](LICENSE).
