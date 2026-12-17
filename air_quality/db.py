from __future__ import annotations

import os
from datetime import date, datetime

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    create_engine,
    delete,
    func,
    or_,
    select,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from air_quality.data import SEED_END, SEED_START, prepare_seed_observations
from air_quality.hourly_data import (
    POLLUTANTS as HOURLY_POLLUTANTS,
    SEED_END as HOURLY_SEED_END,
    SEED_START as HOURLY_SEED_START,
    prepare_seed_observations as prepare_hourly_seed_observations,
)


class Base(DeclarativeBase):
    pass


class Observation(Base):
    __tablename__ = "air_quality_observations"

    date: Mapped[date] = mapped_column(Date, primary_key=True)
    pm25: Mapped[float | None] = mapped_column(Float)
    pm10: Mapped[float | None] = mapped_column(Float)
    o3: Mapped[float | None] = mapped_column(Float)
    no2: Mapped[float | None] = mapped_column(Float)
    so2: Mapped[float | None] = mapped_column(Float)
    co: Mapped[float | None] = mapped_column(Float)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ForecastRun(Base):
    __tablename__ = "forecast_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    training_start: Mapped[date] = mapped_column(Date, nullable=False)
    training_end: Mapped[date] = mapped_column(Date, nullable=False)
    test_start: Mapped[date] = mapped_column(Date, nullable=False)
    test_end: Mapped[date] = mapped_column(Date, nullable=False)


class Forecast(Base):
    __tablename__ = "forecasts"

    run_id: Mapped[int] = mapped_column(
        ForeignKey("forecast_runs.id", ondelete="CASCADE"), primary_key=True
    )
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(40), primary_key=True)
    target: Mapped[str] = mapped_column(String(20), primary_key=True)
    prediction: Mapped[float] = mapped_column(Float, nullable=False)
    actual: Mapped[float | None] = mapped_column(Float)


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    run_id: Mapped[int] = mapped_column(
        ForeignKey("forecast_runs.id", ondelete="CASCADE"), primary_key=True
    )
    model_name: Mapped[str] = mapped_column(String(40), primary_key=True)
    target: Mapped[str] = mapped_column(String(20), primary_key=True)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    r2: Mapped[float] = mapped_column(Float, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)


class AQIDailyForecast(Base):
    __tablename__ = "aqi_daily_forecasts"

    run_id: Mapped[int] = mapped_column(
        ForeignKey("forecast_runs.id", ondelete="CASCADE"), primary_key=True
    )
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(40), primary_key=True)
    aqi: Mapped[int] = mapped_column(Integer, nullable=False)
    category: Mapped[str] = mapped_column(String(60), nullable=False)
    dominant_pollutants: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    subindices: Mapped[dict[str, int | None]] = mapped_column(JSON, nullable=False)
    actual_aqi: Mapped[int | None] = mapped_column(Integer)
    actual_category: Mapped[str | None] = mapped_column(String(60))
    actual_dominant_pollutants: Mapped[list[str] | None] = mapped_column(JSON)
    actual_subindices: Mapped[dict[str, int | None]] = mapped_column(JSON, nullable=False)


class AQIMetric(Base):
    __tablename__ = "aqi_model_metrics"

    run_id: Mapped[int] = mapped_column(
        ForeignKey("forecast_runs.id", ondelete="CASCADE"), primary_key=True
    )
    model_name: Mapped[str] = mapped_column(String(40), primary_key=True)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    r2: Mapped[float] = mapped_column(Float, nullable=False)
    category_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)


class AQIRunMetadata(Base):
    __tablename__ = "aqi_run_metadata"

    run_id: Mapped[int] = mapped_column(
        ForeignKey("forecast_runs.id", ondelete="CASCADE"), primary_key=True
    )
    method_version: Mapped[str] = mapped_column(String(80), nullable=False)
    unit_basis_note: Mapped[str] = mapped_column(Text, nullable=False)


class HourlyObservation(Base):
    __tablename__ = "air_quality_hourly_observations"

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), primary_key=True
    )
    pm25: Mapped[float | None] = mapped_column(Float)
    pm10: Mapped[float | None] = mapped_column(Float)
    o3: Mapped[float | None] = mapped_column(Float)
    no2: Mapped[float | None] = mapped_column(Float)
    so2: Mapped[float | None] = mapped_column(Float)
    co: Mapped[float | None] = mapped_column(Float)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class HourlyForecastRun(Base):
    __tablename__ = "hourly_forecast_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    training_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False
    )
    training_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False
    )
    test_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False
    )
    test_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False
    )
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    method_version: Mapped[str] = mapped_column(String(80), nullable=False)


class HourlyForecast(Base):
    __tablename__ = "hourly_forecasts"

    run_id: Mapped[int] = mapped_column(
        ForeignKey("hourly_forecast_runs.id", ondelete="CASCADE"), primary_key=True
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), primary_key=True
    )
    model_name: Mapped[str] = mapped_column(String(40), primary_key=True)
    target: Mapped[str] = mapped_column(String(20), primary_key=True)
    prediction: Mapped[float] = mapped_column(Float, nullable=False)
    actual: Mapped[float | None] = mapped_column(Float)


class HourlyModelMetric(Base):
    __tablename__ = "hourly_model_metrics"

    run_id: Mapped[int] = mapped_column(
        ForeignKey("hourly_forecast_runs.id", ondelete="CASCADE"), primary_key=True
    )
    model_name: Mapped[str] = mapped_column(String(40), primary_key=True)
    target: Mapped[str] = mapped_column(String(20), primary_key=True)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    r2: Mapped[float] = mapped_column(Float, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)


def make_engine(database_url: str | None = None) -> Engine:
    load_dotenv()
    url = (database_url or os.environ.get("DATABASE_URL", "")).strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is required. Configure a hosted PostgreSQL connection; "
            "this application has no local database fallback."
        )
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    if not url.startswith("postgresql+psycopg://"):
        raise ValueError("DATABASE_URL must point to PostgreSQL using the psycopg driver.")
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800)


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def initialize_schema(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def observation_cleanup_statement():
    return delete(Observation).where(
        or_(Observation.date < SEED_START, Observation.date > SEED_END)
    )


def observation_upsert_statement(frame: pd.DataFrame):
    rows = [
        {key: (None if pd.isna(value) else value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]
    if not rows:
        return None
    statement = insert(Observation).values(rows)
    return statement.on_conflict_do_update(
        index_elements=[Observation.date],
        set_={
            "pm25": statement.excluded.pm25,
            "pm10": statement.excluded.pm10,
            "o3": statement.excluded.o3,
            "no2": statement.excluded.no2,
            "so2": statement.excluded.so2,
            "co": statement.excluded.co,
        },
    )


def seed_observations(engine: Engine, frame: pd.DataFrame) -> int:
    """Atomically keep only validated seed dates and upsert the bundled source."""
    filtered = prepare_seed_observations(frame)
    statement = observation_upsert_statement(filtered)
    if statement is None:
        return 0
    with engine.begin() as connection:
        connection.execute(observation_cleanup_statement())
        connection.execute(statement)
        stored_dates = connection.execute(
            select(Observation.date).order_by(Observation.date)
        ).scalars().all()
        expected_dates = filtered["date"].tolist()
        if stored_dates != expected_dates:
            raise RuntimeError(
                "Observation seed verification failed; database changes were rolled back."
            )
    return len(filtered)


def hourly_observation_cleanup_statement():
    return delete(HourlyObservation).where(
        or_(
            HourlyObservation.timestamp < HOURLY_SEED_START,
            HourlyObservation.timestamp >= HOURLY_SEED_END,
        )
    )


def hourly_observation_upsert_statement(frame: pd.DataFrame):
    rows = [
        {
            key: (None if pd.isna(value) else value)
            for key, value in row.items()
        }
        for row in frame.to_dict(orient="records")
    ]
    if not rows:
        return None
    statement = insert(HourlyObservation).values(rows)
    return statement.on_conflict_do_update(
        index_elements=[HourlyObservation.timestamp],
        set_={
            target: getattr(statement.excluded, target)
            for target in HOURLY_POLLUTANTS
        },
    )


def seed_hourly_observations(engine: Engine, frame: pd.DataFrame) -> int:
    """Atomically refresh only the validated training and November source hours."""
    filtered = prepare_hourly_seed_observations(frame)
    statement = hourly_observation_upsert_statement(filtered)
    if statement is None:
        return 0
    with engine.begin() as connection:
        connection.execute(hourly_observation_cleanup_statement())
        connection.execute(statement)
        stored_timestamps = connection.execute(
            select(HourlyObservation.timestamp).order_by(HourlyObservation.timestamp)
        ).scalars().all()
        expected_timestamps = filtered["timestamp"].tolist()
        if stored_timestamps != expected_timestamps:
            raise RuntimeError(
                "Hourly observation seed verification failed; database changes "
                "were rolled back."
            )
    return len(filtered)


def read_hourly_observations(engine: Engine) -> pd.DataFrame:
    with Session(engine) as session:
        rows = session.scalars(
            select(HourlyObservation).order_by(HourlyObservation.timestamp)
        )
        return pd.DataFrame(
            [
                {
                    "timestamp": row.timestamp,
                    **{target: getattr(row, target) for target in HOURLY_POLLUTANTS},
                }
                for row in rows
            ],
            columns=["timestamp", *HOURLY_POLLUTANTS],
        )


def persist_hourly_evaluation(
    engine: Engine,
    evaluation,
    dataset_fingerprint: str,
    observation_count: int,
) -> int:
    """Persist one complete forecast run and its metrics atomically."""
    from air_quality.hourly_data import TEST_END, TEST_START, TRAIN_END, TRAIN_START
    from air_quality.hourly_pipeline import FORECAST_METHOD_VERSION

    with Session(engine) as session:
        with session.begin():
            run = HourlyForecastRun(
                training_start=TRAIN_START,
                training_end=TRAIN_END,
                test_start=TEST_START,
                test_end=TEST_END,
                observation_count=observation_count,
                dataset_fingerprint=dataset_fingerprint,
                method_version=FORECAST_METHOD_VERSION,
            )
            session.add(run)
            session.flush()
            forecasts = [
                {
                    key: (None if pd.isna(value) else value)
                    for key, value in row.items()
                }
                for row in evaluation.forecasts.to_dict(orient="records")
            ]
            metrics = evaluation.metrics.to_dict(orient="records")
            session.add_all(
                [HourlyForecast(run_id=run.id, **row) for row in forecasts]
            )
            session.add_all(
                [HourlyModelMetric(run_id=run.id, **row) for row in metrics]
            )
        return run.id


def observations_exist(engine: Engine) -> bool:
    with Session(engine) as session:
        return session.scalar(select(func.count()).select_from(Observation)) > 0


def read_observations(engine: Engine) -> pd.DataFrame:
    with Session(engine) as session:
        rows = session.scalars(select(Observation).order_by(Observation.date))
        return pd.DataFrame(
            [
                {
                    "date": row.date,
                    "pm25": row.pm25,
                    "pm10": row.pm10,
                    "o3": row.o3,
                    "no2": row.no2,
                    "so2": row.so2,
                    "co": row.co,
                }
                for row in rows
            ]
        )
