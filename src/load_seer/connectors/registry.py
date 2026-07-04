"""Registry mapping connector names (as used in config YAML) to connector classes."""

from __future__ import annotations

from load_seer.connectors.air_quality import AirQualityConnector
from load_seer.connectors.base import ExogenousConnector
from load_seer.connectors.calendar_holidays import CalendarConnector
from load_seer.connectors.energy_price import EnergyPriceConnector
from load_seer.connectors.grid_system import GridSystemConnector
from load_seer.connectors.macroeconomic import MacroeconomicConnector
from load_seer.connectors.marine import MarineConnector
from load_seer.connectors.solar_irradiance import SolarIrradianceConnector
from load_seer.connectors.typhoon import TyphoonConnector
from load_seer.connectors.weather import WeatherConnector

CONNECTOR_REGISTRY: dict[str, type[ExogenousConnector]] = {
    "weather": WeatherConnector,
    "marine": MarineConnector,
    "air_quality": AirQualityConnector,
    "calendar": CalendarConnector,
    "macroeconomic": MacroeconomicConnector,
    "energy_price": EnergyPriceConnector,
    "grid_system": GridSystemConnector,
    "solar_irradiance": SolarIrradianceConnector,
    "typhoon": TyphoonConnector,
}


def get_connector(name: str, backend: str = "synthetic") -> ExogenousConnector:
    """Instantiate a registered connector by name.

    Args:
        name: Registry key, e.g. "weather".
        backend: ``"synthetic"`` (default) or ``"live"``.

    Returns:
        A new instance of the registered connector class.

    Raises:
        KeyError: If ``name`` is not a registered connector.
    """
    if name not in CONNECTOR_REGISTRY:
        raise KeyError(
            f"Unknown connector '{name}'. Registered connectors: {sorted(CONNECTOR_REGISTRY)}"
        )
    return CONNECTOR_REGISTRY[name](backend=backend)
