from __future__ import annotations

import pandas as pd


def aqi_metric_chart_data(metrics: pd.DataFrame) -> pd.DataFrame:
    chart_data = metrics[["model_name", "mae", "rmse"]].copy()
    chart_data["model_name"] = chart_data["model_name"].replace(
        {"Random Forest": "Random Forest Regressor"}
    )
    chart_data = chart_data.sort_values("mae", kind="stable")
    return chart_data.rename(
        columns={"model_name": "Model", "mae": "MAE", "rmse": "RMSE"}
    ).reset_index(drop=True)
