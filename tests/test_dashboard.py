import json
import os
from pathlib import Path

import pandas as pd
import pytest

from air_quality.dashboard import aqi_metric_chart_data


def test_aqi_metric_chart_data_sorts_by_mae_and_keeps_both_error_metrics():
    metrics = pd.DataFrame(
        [
            {"model_name": "SVR", "mae": 29.77, "rmse": 59.09},
            {"model_name": "LSTM", "mae": 35.83, "rmse": 55.69},
            {"model_name": "Random Forest", "mae": 29.30, "rmse": 58.98},
        ]
    )

    chart_data = aqi_metric_chart_data(metrics)

    assert chart_data.to_dict(orient="records") == [
        {"Model": "Random Forest Regressor", "MAE": 29.30, "RMSE": 58.98},
        {"Model": "SVR", "MAE": 29.77, "RMSE": 59.09},
        {"Model": "LSTM", "MAE": 35.83, "RMSE": 55.69},
    ]


@pytest.mark.skipif(
    os.environ.get("RUN_STREAMLIT_APPTEST") != "1",
    reason="requires configured hosted PostgreSQL",
)
def test_streamlit_app_renders_grouped_aqi_error_chart():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=150)
    assert not app.exception

    specs = [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]
    grouped_bar_specs = [
        spec
        for spec in specs
        if spec.get("mark", {}).get("type") == "bar"
        and "xOffset" in spec.get("encoding", {})
    ]
    assert len(grouped_bar_specs) == 1
