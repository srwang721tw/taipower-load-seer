"""Full pipeline runs end-to-end on synthetic data: train -> evaluate -> predict.

This is the test that proves the scaffold's architecture actually works, not
just that its pieces satisfy interfaces in isolation.
"""

from __future__ import annotations

import math

import pandas as pd

from load_seer.pipeline.evaluate import run_evaluation
from load_seer.pipeline.predict import run_prediction
from load_seer.pipeline.train import run_training
from load_seer.schemas.config import load_experiment_config


def test_full_pipeline_train_evaluate_predict(isolated_mlflow, tmp_path):
    config = load_experiment_config("configs/experiments/demo_wind_chronos.yaml")
    artifacts_root = tmp_path / "artifacts"

    run_id, evaluation = run_training(config, artifacts_root=artifacts_root)
    assert run_id
    assert not math.isnan(evaluation.mase)
    assert evaluation.rmse >= 0

    re_evaluation = run_evaluation(config, run_id, artifacts_root=artifacts_root)
    assert re_evaluation.model_name == "chronos_bolt"
    assert not math.isnan(re_evaluation.mase)

    as_of = pd.Timestamp.now(tz="Asia/Taipei").floor("h")
    forecast = run_prediction(config, run_id, as_of=as_of, horizon=12, artifacts_root=artifacts_root)
    assert len(forecast.point_forecast) == 12
    assert len(forecast.timestamps) == 12
    assert all(not math.isnan(v) for v in forecast.point_forecast)
