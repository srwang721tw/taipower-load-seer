"""Registry mapping model adapter names (as used in config YAML) to adapter classes."""

from __future__ import annotations

from load_seer.models.base import ForecastModelAdapter
from load_seer.models.chronos_bolt import ChronosBoltAdapter
from load_seer.models.informer import InformerAdapter
from load_seer.models.moirai_moe import MoiraiMoEAdapter
from load_seer.models.patchtst import PatchTSTAdapter
from load_seer.models.timesfm import TimesFMAdapter

MODEL_REGISTRY: dict[str, type[ForecastModelAdapter]] = {
    "chronos_bolt": ChronosBoltAdapter,
    "timesfm": TimesFMAdapter,
    "moirai_moe": MoiraiMoEAdapter,
    "patchtst": PatchTSTAdapter,
    "informer": InformerAdapter,
}


def get_model_adapter(name: str, **params) -> ForecastModelAdapter:
    """Instantiate a registered model adapter by name.

    Args:
        name: Registry key, e.g. "chronos_bolt".
        **params: Constructor keyword arguments forwarded to the adapter class.

    Returns:
        A new instance of the registered adapter class.

    Raises:
        KeyError: If ``name`` is not a registered adapter.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model adapter '{name}'. Registered adapters: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**params)
