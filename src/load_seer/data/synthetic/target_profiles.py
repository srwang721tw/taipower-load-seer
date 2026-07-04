"""Synthetic target series sensitivity profiles.

Each profile operationalizes the project's core requirement that the same
exogenous variable matters differently for different targets:
``exogenous_sensitivities`` maps a variable name to a linear coefficient (plus,
for ``kaohsiung_steel_consumption``, a nonlinear cooling-load term) that the
generator uses to combine a base level, seasonal component, weighted exogenous
drivers, and noise into a plausible target series. Compare the near-zero
temperature sensitivity of ``hsinchu_semiconductor_consumption`` (climate-
controlled fabs, process-driven load) against the strong temperature
sensitivity of ``kaohsiung_steel_consumption`` (cooling load).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from load_seer.schemas.target import TargetKind, TargetMetadata, TargetUnit


@dataclass(frozen=True)
class TargetProfile:
    """A synthetic target series' generation parameters.

    Attributes:
        target_id: Unique identifier, matching a key in :data:`TARGET_PROFILES`.
        metadata: The target's identifying metadata.
        base_level: Mean level of the series before seasonal/driver/noise terms.
        seasonal_amplitude: Amplitude of the annual seasonal component.
        exogenous_sensitivities: Mapping of exogenous variable name to linear
            coefficient.
        nonlinear_temperature_squared: Coefficient for an additional
            ``coefficient * max(temperature, 0) ** 2`` term, used to model
            cooling-load curvature; zero (no effect) if unset.
    """

    target_id: str
    metadata: TargetMetadata
    base_level: float
    seasonal_amplitude: float
    exogenous_sensitivities: dict[str, float] = field(default_factory=dict)
    nonlinear_temperature_squared: float = 0.0


TARGET_PROFILES: dict[str, TargetProfile] = {
    "tainan_wind_generation": TargetProfile(
        target_id="tainan_wind_generation",
        metadata=TargetMetadata(
            target_id="tainan_wind_generation",
            kind=TargetKind.GENERATION,
            region="Tainan",
            subtype="wind",
            unit=TargetUnit.MW,
        ),
        base_level=150.0,
        seasonal_amplitude=30.0,
        exogenous_sensitivities={
            "wind_speed": 18.0,
            "wave_height": -5.0,
            "typhoon_warning_level": -40.0,
        },
    ),
    "changhua_solar_generation": TargetProfile(
        target_id="changhua_solar_generation",
        metadata=TargetMetadata(
            target_id="changhua_solar_generation",
            kind=TargetKind.GENERATION,
            region="Changhua",
            subtype="solar",
            unit=TargetUnit.MW,
        ),
        base_level=20.0,
        seasonal_amplitude=5.0,
        exogenous_sensitivities={"ghi": 0.25, "temperature": -0.8, "precipitation": -2.0},
    ),
    "yunlin_renewable_total": TargetProfile(
        target_id="yunlin_renewable_total",
        metadata=TargetMetadata(
            target_id="yunlin_renewable_total",
            kind=TargetKind.GENERATION,
            region="Yunlin",
            subtype="renewable",
            unit=TargetUnit.MW,
        ),
        base_level=100.0,
        seasonal_amplitude=25.0,
        exogenous_sensitivities={
            "ghi": 0.15,
            "wind_speed": 10.0,
            "typhoon_warning_level": -20.0,
        },
    ),
    "hsinchu_semiconductor_consumption": TargetProfile(
        target_id="hsinchu_semiconductor_consumption",
        metadata=TargetMetadata(
            target_id="hsinchu_semiconductor_consumption",
            kind=TargetKind.CONSUMPTION,
            region="Hsinchu",
            subtype="semiconductor",
            unit=TargetUnit.MWH,
        ),
        base_level=800.0,
        seasonal_amplitude=15.0,
        exogenous_sensitivities={
            "temperature": 0.8,
            "industrial_production_index": 6.0,
            "is_holiday": -60.0,
            "is_weekend": -20.0,
        },
    ),
    "kaohsiung_steel_consumption": TargetProfile(
        target_id="kaohsiung_steel_consumption",
        metadata=TargetMetadata(
            target_id="kaohsiung_steel_consumption",
            kind=TargetKind.CONSUMPTION,
            region="Kaohsiung",
            subtype="steel",
            unit=TargetUnit.MWH,
        ),
        base_level=600.0,
        seasonal_amplitude=10.0,
        exogenous_sensitivities={
            "temperature": 4.0,
            "industrial_production_index": 5.0,
            "spot_price": -8.0,
            "is_holiday": -50.0,
        },
        nonlinear_temperature_squared=0.05,
    ),
}
