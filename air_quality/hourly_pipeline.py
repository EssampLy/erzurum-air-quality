from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

from air_quality.hourly_data import (
    POLLUTANTS,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    actuals_for_window,
    training_series,
)


MODEL_NAMES = ("SVR", "Random Forest", "LSTM")
LOOKBACK_HOURS = 24
FORECAST_METHOD_VERSION = "hourly-recursive-linear-svr-rf-lstm-v1"


@dataclass(frozen=True)
class HourlyEvaluation:
    forecasts: pd.DataFrame
    metrics: pd.DataFrame


def _calendar_features(stamp: datetime) -> list[float]:
    hour = stamp.hour + stamp.minute / 60
    day_number = stamp.timetuple().tm_yday
    weekday = stamp.weekday()
    return [
        math.sin(2 * math.pi * hour / 24),
        math.cos(2 * math.pi * hour / 24),
        math.sin(2 * math.pi * weekday / 7),
        math.cos(2 * math.pi * weekday / 7),
        math.sin(2 * math.pi * day_number / 365.25),
        math.cos(2 * math.pi * day_number / 365.25),
    ]


def _supervised_rows(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    values = series.to_numpy(dtype=np.float64)
    timestamps = [stamp.to_pydatetime() for stamp in series.index]
    features, labels = [], []
    for index in range(LOOKBACK_HOURS, len(values)):
        features.append(
            values[index - LOOKBACK_HOURS : index].tolist()
            + _calendar_features(timestamps[index])
        )
        labels.append(values[index])
    return np.asarray(features), np.asarray(labels)


def _fit_lstm(series: pd.Series):
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(1)
    values = series.to_numpy(dtype=np.float32)
    mean = float(values.mean())
    scale = float(values.std()) or 1.0
    normalized = (values - mean) / scale
    timestamps = [stamp.to_pydatetime() for stamp in series.index]
    sequences, labels = [], []
    for index in range(LOOKBACK_HOURS, len(values)):
        sequences.append(
            [
                [
                    float(normalized[position]),
                    *_calendar_features(timestamps[position])[:2],
                    *_calendar_features(timestamps[position])[4:],
                ]
                for position in range(index - LOOKBACK_HOURS, index)
            ]
        )
        labels.append(float(normalized[index]))

    inputs = torch.tensor(np.asarray(sequences), dtype=torch.float32)
    outputs = torch.tensor(np.asarray(labels), dtype=torch.float32).unsqueeze(1)

    class LSTMRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size=5, hidden_size=16, batch_first=True)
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


def _train_models(series: pd.Series) -> tuple[dict[str, object], tuple]:
    features, labels = _supervised_rows(series)
    svr = make_pipeline(
        StandardScaler(),
        LinearSVR(
            C=10.0,
            epsilon=0.1,
            random_state=42,
            dual="auto",
            max_iter=5000,
        ),
    )
    svr.fit(features, labels)
    forest = RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )
    forest.fit(features, labels)
    lstm = _fit_lstm(series)
    return {"SVR": svr, "Random Forest": forest}, lstm


def _forecast_sklearn(model, series: pd.Series) -> list[float]:
    history = series.to_list()
    forecasts = []
    for stamp in pd.date_range(TEST_START, TEST_END, freq="h", inclusive="left"):
        features = np.asarray(
            [
                history[-LOOKBACK_HOURS:]
                + _calendar_features(stamp.to_pydatetime())
            ],
            dtype=np.float64,
        )
        prediction = float(model.predict(features)[0])
        forecasts.append(max(0.0, prediction))
        history.append(max(0.0, prediction))
    return forecasts


def _forecast_lstm(series: pd.Series, model, mean: float, scale: float, torch):
    history = series.to_list()
    history_timestamps = [stamp.to_pydatetime() for stamp in series.index]
    forecasts = []
    model.eval()
    for stamp in pd.date_range(TEST_START, TEST_END, freq="h", inclusive="left"):
        start = len(history) - LOOKBACK_HOURS
        sequence = [
            [
                (float(history[position]) - mean) / scale,
                *_calendar_features(history_timestamps[position])[:2],
                *_calendar_features(history_timestamps[position])[4:],
            ]
            for position in range(start, len(history))
        ]
        with torch.no_grad():
            normalized_prediction = float(
                model(torch.tensor([sequence], dtype=torch.float32)).item()
            )
        prediction = max(0.0, normalized_prediction * scale + mean)
        forecasts.append(prediction)
        history.append(prediction)
        history_timestamps.append(stamp.to_pydatetime())
    return forecasts


def evaluate_hourly(observations: pd.DataFrame) -> HourlyEvaluation:
    """Train through October only and recursively forecast every November hour."""
    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
    timestamps = pd.date_range(TEST_START, TEST_END, freq="h", inclusive="left")

    for target in POLLUTANTS:
        series = training_series(observations, target, TRAIN_START, TRAIN_END)
        sklearn_models, lstm = _train_models(series)
        lstm_model, lstm_mean, lstm_scale, torch = lstm
        model_forecasts = {
            name: _forecast_sklearn(model, series)
            for name, model in sklearn_models.items()
        }
        model_forecasts["LSTM"] = _forecast_lstm(
            series, lstm_model, lstm_mean, lstm_scale, torch
        )
        actuals = actuals_for_window(observations, target, TEST_START, TEST_END)
        actual_values = actuals.to_numpy(dtype=np.float64)
        valid = actuals.notna().to_numpy()
        if not valid.any():
            raise ValueError(f"No November 2026 actual values are available for {target}.")

        for model_name in MODEL_NAMES:
            predictions = np.asarray(model_forecasts[model_name], dtype=np.float64)
            metric_actuals = actual_values[valid]
            metric_predictions = predictions[valid]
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
            for timestamp, prediction, actual in zip(
                timestamps, predictions, actual_values
            ):
                forecast_rows.append(
                    {
                        "timestamp": timestamp.to_pydatetime(),
                        "model_name": model_name,
                        "target": target,
                        "prediction": float(prediction),
                        "actual": None if np.isnan(actual) else float(actual),
                    }
                )

    return HourlyEvaluation(
        forecasts=pd.DataFrame(forecast_rows),
        metrics=pd.DataFrame(metric_rows),
    )


def dataset_fingerprint(observations: pd.DataFrame) -> str:
    """Hash normalized source observations to invalidate stale stored runs."""
    frame = observations.sort_values("timestamp").reset_index(drop=True)
    values = []
    for row in frame[["timestamp", *POLLUTANTS]].itertuples(index=False, name=None):
        timestamp = pd.Timestamp(row[0]).isoformat()
        concentrations = [
            None if pd.isna(value) else format(float(value), ".17g")
            for value in row[1:]
        ]
        values.append([timestamp, *concentrations])
    payload = json.dumps(values, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
