"""`run_prediction` must never construct a GroundTruthProvider.

This is a regression guard against accidentally reintroducing train/serve
skew: real inference has no access to future ground truth, so the predict path
must source every exogenous value through
:func:`~load_seer.exogenous_provider.factory.build_provider`'s forecast-API /
auxiliary-model / climatology backends instead.
"""

from __future__ import annotations

import pandas as pd

from load_seer.exogenous_provider.ground_truth import GroundTruthProvider
from load_seer.pipeline.predict import run_prediction
from load_seer.pipeline.train import run_training
from load_seer.schemas.config import load_experiment_config


def test_run_prediction_never_constructs_ground_truth_provider(isolated_mlflow, tmp_path, monkeypatch):
    config = load_experiment_config("configs/experiments/demo_wind_chronos.yaml")
    artifacts_root = tmp_path / "artifacts"
    run_id, _ = run_training(config, artifacts_root=artifacts_root)

    original_init = GroundTruthProvider.__init__
    construction_calls = []

    def spy_init(self, *args, **kwargs):
        construction_calls.append((args, kwargs))
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(GroundTruthProvider, "__init__", spy_init)

    as_of = pd.Timestamp.now(tz="Asia/Taipei").floor("h")
    run_prediction(config, run_id, as_of=as_of, horizon=12, artifacts_root=artifacts_root)

    assert construction_calls == [], "run_prediction must never construct a GroundTruthProvider"
