from datetime import date

import pandas as pd

from air_quality.data import (
    DATA_PATH,
    SEED_END,
    SEED_START,
    actuals_for_window,
    filter_seed_observations,
    load_observations,
    prepare_seed_observations,
    training_series,
)


def test_bundled_csv_has_daily_november_actuals():
    frame = load_observations(DATA_PATH)
    assert len(frame) == 4326
    assert set(frame.columns) == {"date", "pm25", "pm10", "o3", "no2", "so2", "co"}
    for target in ("pm25", "pm10", "o3", "no2", "so2", "co"):
        assert actuals_for_window(frame, target).notna().sum() == 30
    prepared = prepare_seed_observations(frame)
    assert len(prepared) == 945
    assert prepared["date"].min() == SEED_START
    assert prepared["date"].max() == SEED_END


def test_seed_filter_includes_both_bounds_and_is_idempotent():
    rows = []
    for day in (
        date(2023, 12, 31),
        SEED_START,
        SEED_END,
        date(2026, 12, 1),
    ):
        rows.append(
            {
                "date": day,
                "pm25": 10.0,
                "pm10": 20.0,
                "o3": 3.0,
                "no2": 4.0,
                "so2": 5.0,
                "co": 6.0,
            }
        )
    source = pd.DataFrame(rows)

    filtered_once = filter_seed_observations(source)
    filtered_twice = filter_seed_observations(filtered_once)

    assert filtered_once["date"].tolist() == [SEED_START, SEED_END]
    pd.testing.assert_frame_equal(filtered_once, filtered_twice)


def test_load_observations_normalizes_headers_and_missing_values(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text(
        "date, pm25, pm10, o3, no2, so2, co\n"
        "2026/1/1,10,20,1,2,3,4\n"
        "2026/1/2,,21,1,2,3,4\n",
        encoding="utf-8",
    )
    frame = load_observations(path)
    assert list(frame.columns) == ["date", "pm25", "pm10", "o3", "no2", "so2", "co"]
    assert pd.isna(frame.loc[1, "pm25"])
    assert frame["date"].tolist() == [date(2026, 1, 1), date(2026, 1, 2)]


def test_training_series_fills_only_inside_requested_training_window():
    observations = pd.DataFrame(
        {
            "date": [date(2026, 1, 1), date(2026, 1, 3), date(2026, 11, 1)],
            "pm25": [10.0, 30.0, 9999.0],
        }
    )
    series = training_series(
        observations,
        "pm25",
        start=date(2026, 1, 1),
        end=date(2026, 1, 3),
    )
    assert series.tolist() == [10.0, 20.0, 30.0]
    assert series.index.max().date() == date(2026, 1, 3)


def test_training_series_fills_missing_edge_from_training_window_only():
    observations = pd.DataFrame(
        {
            "date": [date(2026, 1, 2), date(2026, 1, 3), date(2026, 11, 1)],
            "pm25": [None, 30.0, 9999.0],
        }
    )
    series = training_series(
        observations,
        "pm25",
        start=date(2026, 1, 1),
        end=date(2026, 1, 3),
    )
    assert series.tolist() == [30.0, 30.0, 30.0]
    assert series.index.max().date() == date(2026, 1, 3)


def test_actuals_remain_separate_from_training_series():
    observations = pd.DataFrame(
        {"date": [date(2026, 1, 1), date(2026, 11, 1)], "pm10": [12.0, 99.0]}
    )
    actuals = actuals_for_window(
        observations,
        "pm10",
        start=date(2026, 11, 1),
        end=date(2026, 11, 1),
    )
    assert actuals.tolist() == [99.0]
