from datetime import date

import numpy as np
import pandas as pd

from air_quality.pipeline import (
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    evaluate,
)


def test_evaluate_returns_six_pollutants_and_daily_aqi_for_all_models():
    dates = pd.date_range(TRAIN_START, TEST_END, freq="D")
    rows = []
    for index, stamp in enumerate(dates):
        if stamp.date() == date(2026, 5, 27):
            continue
        rows.append(
            {
                "date": stamp.date(),
                "pm25": 25.0 + 5.0 * np.sin(index / 20),
                "pm10": 40.0 + 7.0 * np.cos(index / 17),
                "o3": 18.0 + 4.0 * np.sin(index / 12),
                "no2": 30.0 + 5.0 * np.cos(index / 15),
                "so2": 8.0 + 2.0 * np.sin(index / 18),
                "co": 250.0 + 20.0 * np.cos(index / 14),
            }
        )
    observations = pd.DataFrame(rows)
    result = evaluate(observations)

    assert set(result.metrics["model_name"]) == {"SVR", "Random Forest", "LSTM"}
    assert set(result.metrics["target"]) == {
        "pm25",
        "pm10",
        "o3",
        "no2",
        "so2",
        "co",
    }
    assert len(result.metrics) == 18
    assert len(result.forecasts) == 3 * 6 * 30
    assert result.forecasts["date"].min() == TEST_START
    assert result.forecasts["date"].max() == TEST_END
    assert (result.forecasts["date"] > TRAIN_END).all()
    assert np.isfinite(result.metrics[["mae", "rmse", "r2"]].to_numpy()).all()
    assert len(result.aqi_forecasts) == 3 * 30
    assert len(result.aqi_metrics) == 3
    assert result.aqi_forecasts["actual_aqi"].notna().all()
    assert result.aqi_forecasts["subindices"].map(
        lambda values: set(values) == {"pm25", "pm10", "o3", "no2", "so2", "co"}
    ).all()
