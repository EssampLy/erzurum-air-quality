from __future__ import annotations

from datetime import datetime, timedelta
import math
from pathlib import Path
import re

import pandas as pd


POLLUTANTS = ("pm25", "pm10", "o3", "no2", "so2", "co")
TRAIN_START = datetime(2024, 1, 1)
TRAIN_END = datetime(2026, 11, 1)
TEST_START = TRAIN_END
TEST_END = datetime(2026, 12, 1)
SEED_START = TRAIN_START
SEED_END = TEST_END
TRAIN_HOURS = int((TRAIN_END - TRAIN_START) / timedelta(hours=1))
TEST_HOURS = int((TEST_END - TEST_START) / timedelta(hours=1))
DATA_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "istanbul-aksaray-hourly.xlsx"
)


def _column_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _source_column(value: object) -> str | None:
    labels = reversed(value) if isinstance(value, tuple) else (value,)
    for label in labels:
        key = _column_key(label)
        if key == "tarih":
            return "timestamp"
        for pollutant in POLLUTANTS:
            if key.startswith(pollutant):
                return pollutant
    return None


def _parse_timestamp(value: object) -> datetime:
    if isinstance(value, (pd.Timestamp, datetime)):
        stamp = pd.Timestamp(value)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        stamp = pd.to_datetime(value, unit="D", origin="1899-12-30")
    else:
        stamp = pd.to_datetime(value, dayfirst=True, errors="coerce")
    if pd.isna(stamp):
        raise ValueError(f"Invalid hourly timestamp in workbook: {value!r}")
    if stamp.tzinfo is not None:
        raise ValueError("Workbook timestamps must be local, timezone-naive values.")
    return stamp.to_pydatetime()


def _parse_turkish_number(value: object) -> float | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
    else:
        text = str(value).strip().replace("\u00a0", "").replace(" ", "")
        if not text or text == "-":
            return None
        if "," in text:
            text = text.replace(".", "").replace(",", ".")
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid pollutant value in workbook: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Pollutant values must be finite: {value!r}")
    return number


def load_hourly_observations(
    path: str | Path = DATA_PATH,
) -> pd.DataFrame:
    """Load the two-header-row station workbook and normalize its six targets."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Hourly workbook not found: {source}")

    raw = pd.read_excel(source, header=[0, 1], engine="openpyxl")
    columns: dict[str, object] = {}
    for column in raw.columns:
        normalized = _source_column(column)
        if normalized is not None:
            if normalized in columns:
                raise ValueError(f"Workbook contains duplicate {normalized} columns.")
            columns[normalized] = column
    expected = {"timestamp", *POLLUTANTS}
    missing = expected - columns.keys()
    if missing:
        raise ValueError(f"Workbook is missing required columns: {sorted(missing)}")

    frame = pd.DataFrame(
        {
            "timestamp": raw[columns["timestamp"]].map(_parse_timestamp),
            **{
                target: raw[columns[target]].map(_parse_turkish_number)
                for target in POLLUTANTS
            },
        }
    )
    if frame["timestamp"].duplicated().any():
        raise ValueError("Workbook contains duplicate hourly timestamps.")
    return frame.sort_values("timestamp").reset_index(drop=True)


def filter_seed_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Keep source observations in the inclusive training-plus-November window."""
    required = {"timestamp", *POLLUTANTS}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f"Hourly observations are missing columns: {sorted(missing)}")
    frame = observations.loc[:, ["timestamp", *POLLUTANTS]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    if frame["timestamp"].dt.tz is not None:
        raise ValueError("Hourly observations must use timezone-naive timestamps.")
    frame = frame.loc[
        (frame["timestamp"] >= SEED_START) & (frame["timestamp"] < SEED_END)
    ].sort_values("timestamp").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No observations fall within the supported seed window.")
    if frame["timestamp"].duplicated().any():
        raise ValueError("Hourly observations contain duplicate timestamps.")
    return frame


def training_series(
    observations: pd.DataFrame,
    target: str,
    start: datetime = TRAIN_START,
    end: datetime = TRAIN_END,
) -> pd.Series:
    """Build a complete hourly training series using training data only."""
    if target not in POLLUTANTS:
        raise ValueError(f"Unsupported target: {target}")
    timestamps = pd.to_datetime(observations["timestamp"], errors="raise")
    mask = (timestamps >= start) & (timestamps < end)
    values = pd.Series(
        pd.to_numeric(observations.loc[mask, target], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(timestamps.loc[mask]),
        dtype="float64",
    )
    hourly_index = pd.date_range(start, end, freq="h", inclusive="left")
    series = values.reindex(hourly_index)
    if series.isna().all():
        raise ValueError(f"No training observations are available for {target}.")
    series = series.interpolate(method="time").ffill().bfill()
    if series.isna().any():
        raise ValueError(f"{target} has unfilled training hours.")
    series.index.name = "timestamp"
    return series


def actuals_for_window(
    observations: pd.DataFrame,
    target: str,
    start: datetime = TEST_START,
    end: datetime = TEST_END,
) -> pd.Series:
    """Return observed target values aligned to the requested hourly holdout."""
    if target not in POLLUTANTS:
        raise ValueError(f"Unsupported target: {target}")
    timestamps = pd.to_datetime(observations["timestamp"], errors="raise")
    mask = (timestamps >= start) & (timestamps < end)
    values = pd.Series(
        pd.to_numeric(observations.loc[mask, target], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(timestamps.loc[mask]),
        dtype="float64",
    )
    index = pd.date_range(start, end, freq="h", inclusive="left")
    return values.reindex(index)


def prepare_seed_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Validate training and holdout coverage before mutating PostgreSQL."""
    frame = filter_seed_observations(observations)
    observed_november = pd.DatetimeIndex(
        frame.loc[
            (frame["timestamp"] >= TEST_START) & (frame["timestamp"] < TEST_END),
            "timestamp",
        ]
    )
    expected_november = pd.date_range(
        TEST_START, TEST_END, freq="h", inclusive="left"
    )
    if not observed_november.equals(expected_november):
        raise ValueError(
            "November 2026 is missing hourly timestamps; seed was not applied."
        )
    for target in POLLUTANTS:
        training_series(frame, target)
        actuals = actuals_for_window(frame, target)
        if len(actuals) != TEST_HOURS or not actuals.notna().any():
            raise ValueError(
                f"November 2026 has no usable actual values for {target}; "
                "seed was not applied."
            )
    return frame
