from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = ("date", "pm25", "pm10", "o3", "no2", "so2", "co")
POLLUTANTS = ("pm25", "pm10", "o3", "no2", "so2", "co")
SEED_START = date(2024, 1, 1)
SEED_END = date(2026, 11, 30)
TRAIN_START = SEED_START
TRAIN_END = date(2026, 10, 31)
TEST_START = date(2026, 11, 1)
TEST_END = SEED_END
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "erzurum-air-quality.csv"


def load_observations(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and normalize the bundled daily CSV without modifying its values."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    frame = pd.read_csv(source)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing_columns = set(EXPECTED_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    frame = frame.loc[:, EXPECTED_COLUMNS].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.date
    if frame["date"].duplicated().any():
        raise ValueError("Dataset contains duplicate dates.")
    for column in EXPECTED_COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("date").reset_index(drop=True)


def training_series(
    observations: pd.DataFrame,
    target: str,
    start: date = TRAIN_START,
    end: date = TRAIN_END,
) -> pd.Series:
    """Create a daily target series, interpolating only inside the training window."""
    if target not in POLLUTANTS:
        raise ValueError(f"Unsupported target: {target}")
    dates = pd.to_datetime(observations["date"])
    mask = (dates.dt.date >= start) & (dates.dt.date <= end)
    values = observations.loc[mask, target].copy()
    values.index = pd.DatetimeIndex(pd.to_datetime(observations.loc[mask, "date"]))
    daily = values.astype(float).reindex(pd.date_range(start, end, freq="D"))
    if daily.isna().all():
        raise ValueError(f"No training observations are available for {target}.")
    daily = daily.interpolate(method="time", limit_direction="both")
    if daily.isna().any():
        raise ValueError(f"{target} has missing values at the edge of the training window.")
    daily.index.name = "date"
    return daily


def actuals_for_window(
    observations: pd.DataFrame,
    target: str,
    start: date = TEST_START,
    end: date = TEST_END,
) -> pd.Series:
    dates = pd.to_datetime(observations["date"])
    mask = (dates.dt.date >= start) & (dates.dt.date <= end)
    actuals = observations.loc[mask, ["date", target]].copy()
    actuals.index = pd.DatetimeIndex(pd.to_datetime(actuals["date"]))
    return pd.to_numeric(actuals[target], errors="coerce").reindex(
        pd.date_range(start, end, freq="D")
    )


def filter_seed_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Keep only the inclusive raw-observation seed interval."""
    required = set(EXPECTED_COLUMNS)
    if not required.issubset(observations.columns):
        missing = sorted(required - set(observations.columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")
    frame = observations.loc[:, EXPECTED_COLUMNS].copy()
    parsed_dates = pd.to_datetime(frame["date"], errors="raise").dt.date
    in_range = (parsed_dates >= SEED_START) & (parsed_dates <= SEED_END)
    frame["date"] = parsed_dates
    frame = frame.loc[in_range].sort_values("date").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No observations fall within the supported seed date range.")
    if frame["date"].duplicated().any():
        raise ValueError("Dataset contains duplicate dates within the seed range.")
    if not frame["date"].between(SEED_START, SEED_END).all():
        raise ValueError("Filtered observations exceed the supported seed range.")
    return frame


def prepare_seed_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Filter and validate source/training/holdout data before database mutation."""
    frame = filter_seed_observations(observations)
    for target in POLLUTANTS:
        training_series(frame, target, TRAIN_START, TRAIN_END)
        actuals = actuals_for_window(frame, target, TEST_START, TEST_END)
        if actuals.isna().any():
            raise ValueError(
                f"November 2026 actual values are incomplete for {target}; seed was not applied."
            )
    return frame
