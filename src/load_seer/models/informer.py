"""Informer trainable transformer adapter (GPU tier, via `neuralforecast`)."""

from __future__ import annotations

from load_seer.models._neuralforecast_common import NeuralForecastAdapterBase


class InformerAdapter(NeuralForecastAdapterBase):
    """Informer: a trainable, exogenous-aware long-sequence transformer baseline.

    Wraps ``neuralforecast.models.Informer``. Requires the ``gpu`` extra
    (``uv sync --extra gpu``) to actually fit/predict; importing/registering this
    class does not.
    """

    model_class_name = "Informer"
