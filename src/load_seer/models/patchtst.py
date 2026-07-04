"""PatchTST trainable transformer adapter (GPU tier, via `neuralforecast`)."""

from __future__ import annotations

from load_seer.models._neuralforecast_common import NeuralForecastAdapterBase


class PatchTSTAdapter(NeuralForecastAdapterBase):
    """PatchTST: a trainable, exogenous-aware transformer baseline.

    Wraps ``neuralforecast.models.PatchTST``. Requires the ``gpu`` extra
    (``uv sync --extra gpu``) to actually fit/predict; importing/registering this
    class does not.
    """

    model_class_name = "PatchTST"
