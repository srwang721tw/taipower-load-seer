"""Synthetic data generation orchestrator: fabricates and persists all demo data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from load_seer.data.synthetic import exogenous_series
from load_seer.data.synthetic.noise import ar1_noise, region_seed, seasonal_component
from load_seer.data.synthetic.target_profiles import TARGET_PROFILES, TargetProfile
from load_seer.schemas.exogenous import EXOGENOUS_TIMESTAMP_COLUMN, EXOGENOUS_VARIABLE_COLUMN
from load_seer.utils.io import write_parquet
from load_seer.utils.time_utils import hourly_index

_HOURS_PER_YEAR = 8760.0

_EXOGENOUS_FABRICATORS = {
    "weather": exogenous_series.fabricate_weather,
    "marine": exogenous_series.fabricate_marine,
    "air_quality": exogenous_series.fabricate_air_quality,
    "calendar": exogenous_series.fabricate_calendar,
    "macroeconomic": exogenous_series.fabricate_macroeconomic,
    "energy_price": exogenous_series.fabricate_energy_price,
    "grid_system": exogenous_series.fabricate_grid_system,
    "solar_irradiance": exogenous_series.fabricate_solar_irradiance,
    "typhoon": exogenous_series.fabricate_typhoon,
}

_COASTAL_REGIONS = {"tainan", "changhua", "yunlin"}


def generate_target_series(profile_name: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fabricate one target series from its sensitivity profile and fabricated drivers.

    Args:
        profile_name: Key into :data:`~load_seer.data.synthetic.target_profiles.TARGET_PROFILES`.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Long-format target frame with columns "timestamp", "value".

    Raises:
        KeyError: If ``profile_name`` is not a registered profile.
    """
    if profile_name not in TARGET_PROFILES:
        raise KeyError(
            f"Unknown synthetic target profile '{profile_name}'. Known: {sorted(TARGET_PROFILES)}"
        )
    return _generate_from_profile(TARGET_PROFILES[profile_name], start, end)


def _generate_from_profile(
    profile: TargetProfile, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    region = profile.metadata.region
    index = hourly_index(start, end)
    seed = region_seed(region, profile.target_id)

    value = (
        profile.base_level
        + seasonal_component(index, amplitude=profile.seasonal_amplitude, period_hours=_HOURS_PER_YEAR)
        + ar1_noise(len(index), phi=0.7, sigma=profile.base_level * 0.02, seed=seed)
    )

    driver_frames = region_exogenous_frames(region, start, end)
    for variable, coefficient in profile.exogenous_sensitivities.items():
        value = value + coefficient * _lookup_variable(driver_frames, variable, index)

    if profile.nonlinear_temperature_squared and "weather" in driver_frames:
        temperature = _lookup_variable(driver_frames, "temperature", index)
        value = value + profile.nonlinear_temperature_squared * np.clip(temperature, 0, None) ** 2

    return pd.DataFrame({"timestamp": index, "value": np.clip(value, a_min=0.0, a_max=None)})


def region_exogenous_frames(
    region: str, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, pd.DataFrame]:
    """Fabricate every exogenous category's data for one region.

    Marine data is only fabricated for coastal regions, since it is only
    meaningful for offshore-adjacent generation targets.

    Args:
        region: Region to fabricate data for.
        start: First timestamp (inclusive).
        end: Last timestamp (inclusive).

    Returns:
        Mapping of category name to its fabricated long-format frame.
    """
    frames = {}
    for category, fabricate in _EXOGENOUS_FABRICATORS.items():
        if category == "marine" and region.lower() not in _COASTAL_REGIONS:
            continue
        frames[category] = fabricate(region, start, end)
    return frames


def _lookup_variable(
    frames: dict[str, pd.DataFrame], variable: str, index: pd.DatetimeIndex
) -> np.ndarray:
    for frame in frames.values():
        subset = frame[frame[EXOGENOUS_VARIABLE_COLUMN] == variable]
        if not subset.empty:
            return (
                subset.set_index(EXOGENOUS_TIMESTAMP_COLUMN)["value"]
                .reindex(index)
                .ffill()
                .bfill()
                .to_numpy()
            )
    return np.zeros(len(index))


def generate_all_demo_data(output_dir: str | Path, months: int = 18) -> None:
    """Fabricate every demo target and exogenous instance and write them to Parquet.

    Args:
        output_dir: Directory to write generated Parquet files under (typically
            ``data/synthetic``).
        months: Number of months of hourly data to generate, ending "now".
    """
    output_dir = Path(output_dir)
    end = pd.Timestamp.now(tz="Asia/Taipei").floor("h")
    start = end - pd.DateOffset(months=months)

    regions_written: set[str] = set()
    for profile_name, profile in TARGET_PROFILES.items():
        target_df = generate_target_series(profile_name, start, end)
        write_parquet(target_df, output_dir / "targets" / f"{profile_name}.parquet")

        region = profile.metadata.region
        if region not in regions_written:
            for category, frame in region_exogenous_frames(region, start, end).items():
                write_parquet(frame, output_dir / "exogenous" / f"{category}_{region.lower()}.parquet")
            regions_written.add(region)
