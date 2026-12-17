from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

import air_quality.db as db_module
from air_quality.db import (
    AQIDailyForecast,
    AQIMetric,
    AQIRunMetadata,
    HourlyForecast,
    HourlyForecastRun,
    HourlyModelMetric,
    HourlyObservation,
    hourly_observation_cleanup_statement,
    hourly_observation_upsert_statement,
    make_engine,
    observation_cleanup_statement,
    observation_upsert_statement,
    persist_hourly_evaluation,
)


def test_database_requires_hosted_postgresql(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("air_quality.db.load_dotenv", lambda: None)
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        make_engine()


def test_database_rejects_local_or_other_database_urls():
    with pytest.raises(ValueError, match="PostgreSQL"):
        make_engine("sqlite:///local.db")


def test_seed_statement_is_postgresql_upsert():
    frame = pd.DataFrame(
        [{"date": pd.Timestamp("2026-01-01").date(), "pm25": 10.0, "pm10": None}]
    )
    statement = observation_upsert_statement(frame)
    sql = str(statement.compile(dialect=postgresql.dialect()))
    assert "ON CONFLICT (date) DO UPDATE" in sql
    assert "pm25" in sql


def test_aqi_tables_are_additive_postgresql_schema():
    aqi_table = str(
        CreateTable(AQIDailyForecast.__table__).compile(dialect=postgresql.dialect())
    )
    metric_table = str(
        CreateTable(AQIMetric.__table__).compile(dialect=postgresql.dialect())
    )
    run_metadata_table = str(
        CreateTable(AQIRunMetadata.__table__).compile(dialect=postgresql.dialect())
    )
    assert "aqi_daily_forecasts" in aqi_table
    assert "subindices JSON" in aqi_table
    assert "aqi_model_metrics" in metric_table
    assert "category_accuracy FLOAT" in metric_table
    assert "aqi_run_metadata" in run_metadata_table
    assert "method_version" in run_metadata_table


def test_cleanup_statement_only_deletes_observations_outside_inclusive_window():
    sql = str(
        observation_cleanup_statement().compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )
    assert "DELETE FROM air_quality_observations" in sql
    assert "date < '2024-01-01'" in sql
    assert "date > '2026-11-30'" in sql
    assert "forecast_runs" not in sql
    assert "forecasts" not in sql


def test_seed_verification_failure_rolls_back_cleanup_and_upsert(monkeypatch):
    import air_quality.db as db_module

    seed_frame = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2024-01-01").date(),
                "pm25": 1.0,
                "pm10": 2.0,
                "o3": 3.0,
                "no2": 4.0,
                "so2": 5.0,
                "co": 6.0,
            }
        ]
    )
    monkeypatch.setattr(
        db_module, "prepare_seed_observations", lambda frame: seed_frame
    )

    class Result:
        def scalars(self):
            return self

        def all(self):
            return []

    class Connection:
        def __init__(self):
            self.statements = []

        def execute(self, statement):
            self.statements.append(statement)
            return Result()

    class Transaction:
        def __init__(self):
            self.connection = Connection()
            self.rolled_back = False

        def __enter__(self):
            return self.connection

        def __exit__(self, exception_type, exception, traceback):
            self.rolled_back = exception_type is not None
            return False

    class Engine:
        def __init__(self):
            self.transaction = Transaction()

        def begin(self):
            return self.transaction

    engine = Engine()
    with pytest.raises(RuntimeError, match="rolled back"):
        db_module.seed_observations(engine, seed_frame)

    assert engine.transaction.rolled_back
    assert len(engine.transaction.connection.statements) == 3


def test_hourly_tables_are_additive_and_use_timestamp_keys():
    observation_table = str(
        CreateTable(HourlyObservation.__table__).compile(
            dialect=postgresql.dialect()
        )
    )
    forecast_table = str(
        CreateTable(HourlyForecast.__table__).compile(dialect=postgresql.dialect())
    )
    run_table = str(
        CreateTable(HourlyForecastRun.__table__).compile(
            dialect=postgresql.dialect()
        )
    )
    metric_table = str(
        CreateTable(HourlyModelMetric.__table__).compile(
            dialect=postgresql.dialect()
        )
    )

    assert "air_quality_hourly_observations" in observation_table
    assert "timestamp TIMESTAMP WITHOUT TIME ZONE NOT NULL" in observation_table
    assert "hourly_forecast_runs" in run_table
    assert "dataset_fingerprint VARCHAR(64)" in run_table
    assert "hourly_forecasts" in forecast_table
    assert "actual FLOAT" in forecast_table
    assert "hourly_model_metrics" in metric_table
    assert "sample_count INTEGER" in metric_table


def test_hourly_seed_compiles_postgresql_upsert_and_exact_cleanup():
    frame = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-11-01 00:00"),
                "pm25": 10.0,
                "pm10": None,
                "o3": 3.0,
                "no2": 4.0,
                "so2": 5.0,
                "co": 6.0,
            }
        ]
    )

    upsert = str(
        hourly_observation_upsert_statement(frame).compile(
            dialect=postgresql.dialect()
        )
    )
    cleanup = str(
        hourly_observation_cleanup_statement().compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )

    assert "ON CONFLICT (timestamp) DO UPDATE" in upsert
    assert "air_quality_hourly_observations" in upsert
    assert "timestamp < '2024-01-01 00:00:00'" in cleanup
    assert "timestamp >= '2026-12-01 00:00:00'" in cleanup
    assert "hourly_forecasts" not in cleanup


def test_hourly_evaluation_persistence_writes_run_forecasts_and_metrics(monkeypatch):
    class FakeSession:
        def __init__(self):
            self.added = []
            self.added_groups = []

        def __enter__(self):
            return self

        def __exit__(self, exception_type, exception, traceback):
            return False

        def begin(self):
            return self

        def add(self, value):
            self.added.append(value)

        def flush(self):
            self.added[0].id = 41

        def add_all(self, values):
            self.added_groups.append(values)

    fake_session = FakeSession()
    monkeypatch.setattr(db_module, "Session", lambda engine: fake_session)
    evaluation = type(
        "Evaluation",
        (),
        {
            "forecasts": pd.DataFrame(
                [
                    {
                        "timestamp": datetime(2026, 11, 1),
                        "model_name": "SVR",
                        "target": "pm25",
                        "prediction": 10.5,
                        "actual": 11.0,
                    },
                    {
                        "timestamp": datetime(2026, 11, 1, 1),
                        "model_name": "SVR",
                        "target": "pm25",
                        "prediction": 10.0,
                        "actual": np.nan,
                    },
                ]
            ),
            "metrics": pd.DataFrame(
                [
                    {
                        "model_name": "SVR",
                        "target": "pm25",
                        "mae": 0.5,
                        "rmse": 0.5,
                        "r2": 0.0,
                        "sample_count": 1,
                    }
                ]
            ),
        },
    )()

    run_id = persist_hourly_evaluation(
        object(), evaluation, "a" * 64, observation_count=123
    )

    run = fake_session.added[0]
    saved_forecasts, saved_metrics = fake_session.added_groups
    assert run_id == 41
    assert run.training_start == datetime(2024, 1, 1)
    assert run.training_end == datetime(2026, 11, 1)
    assert run.test_start == datetime(2026, 11, 1)
    assert run.test_end == datetime(2026, 12, 1)
    assert run.created_at is None
    assert run.dataset_fingerprint == "a" * 64
    assert run.observation_count == 123
    assert len(saved_forecasts) == 2
    assert saved_forecasts[0].actual == 11.0
    assert saved_forecasts[1].actual is None
    assert len(saved_metrics) == 1
    assert saved_metrics[0].sample_count == 1
    assert saved_metrics[0].run_id == run_id
