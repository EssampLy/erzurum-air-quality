from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import air_quality.hourly_pipeline as pipeline


def test_hourly_evaluation_is_recursive_and_holdout_actuals_do_not_change_predictions(
    monkeypatch,
):
    train_start = datetime(2024, 1, 1)
    train_end = train_start + timedelta(hours=48)
    test_start = train_end
    test_end = test_start + timedelta(hours=4)
    monkeypatch.setattr(pipeline, "TRAIN_START", train_start)
    monkeypatch.setattr(pipeline, "TRAIN_END", train_end)
    monkeypatch.setattr(pipeline, "TEST_START", test_start)
    monkeypatch.setattr(pipeline, "TEST_END", test_end)

    timestamps = pd.date_range(train_start, test_end, freq="h", inclusive="left")
    rows = []
    for index, timestamp in enumerate(timestamps):
        row = {"timestamp": timestamp}
        for pollutant_index, target in enumerate(pipeline.POLLUTANTS):
            row[target] = (
                12.0
                + pollutant_index * 3
                + np.sin(index / 4)
                + np.cos(index / 7)
            )
        rows.append(row)
    observations = pd.DataFrame(rows)
    observations.loc[
        observations["timestamp"] == test_start, "pm25"
    ] = np.nan

    first = pipeline.evaluate_hourly(observations)
    altered_holdout = observations.copy()
    test_mask = altered_holdout["timestamp"] >= test_start
    altered_holdout.loc[test_mask, list(pipeline.POLLUTANTS)] += 50_000
    second = pipeline.evaluate_hourly(altered_holdout)

    pd.testing.assert_frame_equal(
        first.forecasts[["timestamp", "model_name", "target", "prediction"]],
        second.forecasts[["timestamp", "model_name", "target", "prediction"]],
    )
    assert len(first.forecasts) == 3 * 6 * 4
    assert len(first.metrics) == 3 * 6
    assert first.forecasts["timestamp"].min() == test_start
    assert first.forecasts["timestamp"].max() == test_end - timedelta(hours=1)
    pm25_metrics = first.metrics.loc[first.metrics["target"] == "pm25"]
    assert set(pm25_metrics["sample_count"]) == {3}
    other_metrics = first.metrics.loc[first.metrics["target"] != "pm25"]
    assert set(other_metrics["sample_count"]) == {4}
    assert np.isfinite(first.metrics[["mae", "rmse", "r2"]].to_numpy()).all()
