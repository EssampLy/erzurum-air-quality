from datetime import datetime, timedelta

import pandas as pd
import pytest
from openpyxl import Workbook

from air_quality.hourly_data import (
    DATA_PATH,
    POLLUTANTS,
    TEST_END,
    TEST_HOURS,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    actuals_for_window,
    filter_seed_observations,
    load_hourly_observations,
    prepare_seed_observations,
    training_series,
)


def test_packaged_workbook_has_exact_hourly_windows_and_real_missing_values():
    source = load_hourly_observations(DATA_PATH)
    assert len(source) == 25_945
    assert source.loc[0, "timestamp"] == datetime(2024, 1, 1, 7)
    assert source.loc[0, ["pm10", "pm25", "so2", "co", "no2", "o3"]].tolist() == [
        88.0,
        54.1,
        12.9,
        467.4,
        74.0,
        3.0,
    ]

    seed = prepare_seed_observations(source)
    assert len(seed) == 25_553
    assert seed["timestamp"].min() == datetime(2024, 1, 1, 7)
    assert seed["timestamp"].max() == datetime(2026, 11, 30, 23)

    train_mask = (seed["timestamp"] >= TRAIN_START) & (seed["timestamp"] < TRAIN_END)
    test_mask = (seed["timestamp"] >= TEST_START) & (seed["timestamp"] < TEST_END)
    assert seed.loc[train_mask].shape[0] == 24_833
    assert seed.loc[test_mask].shape[0] == TEST_HOURS == 720
    assert seed.loc[test_mask, "timestamp"].tolist() == list(
        pd.date_range(TEST_START, TEST_END, freq="h", inclusive="left")
    )
    assert {
        target: int(seed.loc[test_mask, target].notna().sum())
        for target in POLLUTANTS
    } == {
        "pm25": 572,
        "pm10": 654,
        "o3": 649,
        "no2": 649,
        "so2": 621,
        "co": 649,
    }

    training = training_series(seed, "pm25")
    assert len(training) == 24_840
    assert training.index[0] == pd.Timestamp(TRAIN_START)
    assert training.index[-1] == pd.Timestamp(TRAIN_END - timedelta(hours=1))
    assert training.notna().all()
    assert training.iloc[:7].eq(training.iloc[7]).all()


def test_excel_parser_handles_two_header_rows_turkish_values_and_dash(tmp_path):
    workbook_path = tmp_path / "station.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Tarih", "İstanbul - Aksaray", None, None, None, None, None])
    sheet.append(
        [
            None,
            "PM10 ( µg/m3 )",
            "PM 2.5 ( µg/m3 )",
            "SO2 ( µg/m3 )",
            "CO ( µg/m3 )",
            "NO2 ( µg/m3 )",
            "O3 ( µg/m3 )",
        ]
    )
    sheet.append(
        [datetime(2024, 1, 1), "1.695,20", "54,10", "-", "467,40", "74,00", "3,00"]
    )
    workbook.save(workbook_path)

    frame = load_hourly_observations(workbook_path)
    assert frame.loc[0, "timestamp"] == datetime(2024, 1, 1)
    assert frame.loc[0, "pm10"] == 1695.2
    assert frame.loc[0, "pm25"] == 54.1
    assert pd.isna(frame.loc[0, "so2"])
    assert frame.loc[0, "co"] == 467.4


def test_seed_filter_uses_exact_inclusive_start_and_exclusive_end():
    timestamps = [
        TRAIN_START - timedelta(hours=1),
        TRAIN_START,
        TEST_END - timedelta(hours=1),
        TEST_END,
    ]
    source = pd.DataFrame(
        [
            {"timestamp": stamp, **{target: 1.0 for target in POLLUTANTS}}
            for stamp in timestamps
        ]
    )

    filtered = filter_seed_observations(source)

    assert filtered["timestamp"].tolist() == [TRAIN_START, TEST_END - timedelta(hours=1)]


def test_training_series_does_not_read_holdout_values():
    source = pd.DataFrame(
        {
            "timestamp": [
                TRAIN_START,
                TRAIN_START + timedelta(hours=2),
                TEST_START,
            ],
            "pm25": [10.0, 30.0, 99_999.0],
        }
    )

    series = training_series(
        source,
        "pm25",
        start=TRAIN_START,
        end=TRAIN_START + timedelta(hours=3),
    )

    assert series.tolist() == [10.0, 20.0, 30.0]
    assert len(series) == 3


def test_seed_rejects_missing_november_timestamps_before_database_writes():
    source = load_hourly_observations(DATA_PATH)
    missing_stamp = TEST_START + timedelta(hours=1)
    source = source.loc[source["timestamp"] != missing_stamp]

    with pytest.raises(ValueError, match="missing hourly timestamps"):
        prepare_seed_observations(source)


def test_actuals_keep_unobserved_pollutant_hours_missing():
    source = load_hourly_observations(DATA_PATH)

    actuals = actuals_for_window(source, "pm25")

    assert len(actuals) == TEST_HOURS
    assert actuals.notna().sum() == 572
    assert actuals.isna().sum() == 148
