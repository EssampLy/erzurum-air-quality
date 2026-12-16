from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from air_quality.aqi import calculate_aqi, overall_aqi, pollutant_subindices
from air_quality.data import (
    POLLUTANTS,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    actuals_for_window,
    training_series,
)


TARGETS = POLLUTANTS
LAG_DAYS = 7
LSTM_LOOKBACK = 14
MODEL_NAMES = ("SVR", "Random Forest", "LSTM")


@dataclass(frozen=True)
class Evaluation:
    forecasts: pd.DataFrame
    metrics: pd.DataFrame
    aqi_forecasts: pd.DataFrame
    aqi_metrics: pd.DataFrame


def _calendar_features(day: date) -> list[float]:
    day_number = day.timetuple().tm_yday
    weekday = day.weekday()
    return [
        math.sin(2 * math.pi * day_number / 365.25),
        math.cos(2 * math.pi * day_number / 365.25),
        math.sin(2 * math.pi * weekday / 7),
        math.cos(2 * math.pi * weekday / 7),
    ]


def _supervised_rows(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    values = series.to_numpy(dtype=np.float64)
    days = [stamp.date() for stamp in series.index]
    features, labels = [], []
    for index in range(LAG_DAYS, len(values)):
        features.append(
            values[index - LAG_DAYS : index].tolist()
            + _calendar_features(days[index])
        )
        labels.append(values[index])
    return np.asarray(features), np.asarray(labels)


def _train_sklearn_models(series: pd.Series) -> dict[str, object]:
    features, labels = _supervised_rows(series)
    svr = make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.1))
    svr.fit(features, labels)
    forest = RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )
    forest.fit(features, labels)
    return {"SVR": svr, "Random Forest": forest}


def _fit_lstm(series: pd.Series):
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(1)
    values = series.to_numpy(dtype=np.float32)
    mean = float(values.mean())
    scale = float(values.std()) or 1.0
    normalized = (values - mean) / scale
    days = [stamp.date() for stamp in series.index]
    sequences, labels = [], []
    for index in range(LSTM_LOOKBACK, len(values)):
        sequences.append(
            [
                [
                    float(normalized[position]),
                    *_calendar_features(days[position])[:2],
                ]
                for position in range(index - LSTM_LOOKBACK, index)
            ]
        )
        labels.append(float(normalized[index]))

    inputs = torch.tensor(np.asarray(sequences), dtype=torch.float32)
    outputs = torch.tensor(np.asarray(labels), dtype=torch.float32).unsqueeze(1)

    class LSTMRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size=3, hidden_size=16, batch_first=True)
            self.output = nn.Linear(16, 1)

        def forward(self, batch):
            sequence, _ = self.lstm(batch)
            return self.output(sequence[:, -1, :])

    model = LSTMRegressor()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = nn.MSELoss()
    model.train()
    for _ in range(60):
        optimizer.zero_grad()
        loss = loss_function(model(inputs), outputs)
        loss.backward()
        optimizer.step()
    model.eval()
    return model, mean, scale, torch


def _forecast_sklearn(model, series: pd.Series) -> list[float]:
    history = series.to_list()
    forecasts = []
    day = TEST_START
    while day <= TEST_END:
        features = np.asarray(
            [history[-LAG_DAYS:] + _calendar_features(day)], dtype=np.float64
        )
        prediction = float(model.predict(features)[0])
        forecasts.append(prediction)
        history.append(prediction)
        day += timedelta(days=1)
    return forecasts


def _forecast_lstm(series: pd.Series, model, mean: float, scale: float, torch) -> list[float]:
    history = series.to_list()
    history_dates = [stamp.date() for stamp in series.index]
    forecasts = []
    day = TEST_START
    model.eval()
    while day <= TEST_END:
        start = len(history) - LSTM_LOOKBACK
        sequence = [
            [
                (float(history[position]) - mean) / scale,
                *_calendar_features(history_dates[position])[:2],
            ]
            for position in range(start, len(history))
        ]
        with torch.no_grad():
            normalized_prediction = float(
                model(torch.tensor([sequence], dtype=torch.float32)).item()
            )
        prediction = normalized_prediction * scale + mean
        forecasts.append(prediction)
        history.append(prediction)
        history_dates.append(day)
        day += timedelta(days=1)
    return forecasts


def evaluate(observations: pd.DataFrame) -> Evaluation:
    """Fit each pollutant only on Jan–Oct 2026 and recursively forecast November."""
    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
    dates = pd.date_range(TEST_START, TEST_END, freq="D")
    predictions: dict[str, dict[str, list[float]]] = {
        model_name: {} for model_name in MODEL_NAMES
    }
    actual_values: dict[str, np.ndarray] = {}

    for target in TARGETS:
        series = training_series(observations, target, TRAIN_START, TRAIN_END)
        sklearn_models = _train_sklearn_models(series)
        lstm_model, lstm_mean, lstm_scale, torch = _fit_lstm(series)
        model_forecasts = {
            name: _forecast_sklearn(model, series)
            for name, model in sklearn_models.items()
        }
        model_forecasts["LSTM"] = _forecast_lstm(
            series, lstm_model, lstm_mean, lstm_scale, torch
        )
        for model_name, target_predictions in model_forecasts.items():
            predictions[model_name][target] = [
                max(0.0, float(value)) for value in target_predictions
            ]
        actuals = actuals_for_window(observations, target, TEST_START, TEST_END)
        actual_values[target] = actuals.to_numpy(dtype=np.float64)
        valid = actuals.notna().to_numpy()
        if not valid.any():
            raise ValueError(f"No November actual values are available for {target}.")

        for model_name, target_predictions in model_forecasts.items():
            prediction_array = np.asarray(
                [max(0.0, float(value)) for value in target_predictions], dtype=np.float64
            )
            actual_array = actuals.to_numpy(dtype=np.float64)
            metric_actuals = actual_array[valid]
            metric_predictions = prediction_array[valid]
            metric_rows.append(
                {
                    "model_name": model_name,
                    "target": target,
                    "mae": float(mean_absolute_error(metric_actuals, metric_predictions)),
                    "rmse": float(
                        np.sqrt(mean_squared_error(metric_actuals, metric_predictions))
                    ),
                    "r2": float(r2_score(metric_actuals, metric_predictions)),
                    "sample_count": int(valid.sum()),
                }
            )
            for forecast_date, prediction, actual in zip(
                dates.date, prediction_array, actual_array
            ):
                forecast_rows.append(
                    {
                        "date": forecast_date,
                        "model_name": model_name,
                        "target": target,
                        "prediction": float(prediction),
                        "actual": None if np.isnan(actual) else float(actual),
                    }
                )

    aqi_forecast_rows: list[dict] = []
    aqi_metric_rows: list[dict] = []
    actual_aqi_values: list[int | None] = []
    actual_aqi_categories: list[str | None] = []
    actual_subindices_by_day: list[dict[str, int | None]] = []
    for day_index in range(len(dates)):
        if all(np.isfinite(actual_values[target][day_index]) for target in TARGETS):
            actual_result = calculate_aqi(
                {
                    target: float(actual_values[target][day_index])
                    for target in TARGETS
                }
            )
            actual_aqi_values.append(actual_result["aqi"])
            actual_aqi_categories.append(actual_result["category"])
            actual_subindices_by_day.append(actual_result["subindices"])
        else:
            actual_aqi_values.append(None)
            actual_aqi_categories.append(None)
            actual_subindices_by_day.append(
                pollutant_subindices(
                    {
                        target: (
                            float(actual_values[target][day_index])
                            if np.isfinite(actual_values[target][day_index])
                            else None
                        )
                        for target in TARGETS
                    }
                )
            )

    for model_name in MODEL_NAMES:
        valid_predictions: list[int] = []
        valid_actuals: list[int] = []
        valid_categories: list[bool] = []
        for day_index, forecast_date in enumerate(dates.date):
            model_aqi = calculate_aqi(
                {
                    target: predictions[model_name][target][day_index]
                    for target in TARGETS
                }
            )
            actual_aqi = actual_aqi_values[day_index]
            actual_category = actual_aqi_categories[day_index]
            aqi_forecast_rows.append(
                {
                    "date": forecast_date,
                    "model_name": model_name,
                    "aqi": model_aqi["aqi"],
                    "category": model_aqi["category"],
                    "dominant_pollutants": model_aqi["dominant_pollutants"],
                    "subindices": model_aqi["subindices"],
                    "actual_aqi": actual_aqi,
                    "actual_category": actual_category,
                    "actual_dominant_pollutants": (
                        overall_aqi(actual_subindices_by_day[day_index])[
                            "dominant_pollutants"
                        ]
                        if actual_aqi is not None
                        else []
                    ),
                    "actual_subindices": actual_subindices_by_day[day_index],
                }
            )
            if actual_aqi is not None:
                valid_predictions.append(model_aqi["aqi"])
                valid_actuals.append(actual_aqi)
                valid_categories.append(model_aqi["category"] == actual_category)

        if not valid_actuals:
            raise ValueError("No complete November pollutant rows are available for AQI evaluation.")
        aqi_metric_rows.append(
            {
                "model_name": model_name,
                "mae": float(mean_absolute_error(valid_actuals, valid_predictions)),
                "rmse": float(
                    np.sqrt(mean_squared_error(valid_actuals, valid_predictions))
                ),
                "r2": float(r2_score(valid_actuals, valid_predictions)),
                "category_accuracy": float(np.mean(valid_categories)),
                "sample_count": len(valid_actuals),
            }
        )

    return Evaluation(
        forecasts=pd.DataFrame(forecast_rows),
        metrics=pd.DataFrame(metric_rows),
        aqi_forecasts=pd.DataFrame(aqi_forecast_rows),
        aqi_metrics=pd.DataFrame(aqi_metric_rows),
    )
