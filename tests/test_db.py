import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from air_quality.db import (
    AQIDailyForecast,
    AQIMetric,
    AQIRunMetadata,
    make_engine,
    observation_cleanup_statement,
    observation_upsert_statement,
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
