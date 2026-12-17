from __future__ import annotations

from datetime import timedelta

import pandas as pd
import streamlit as st
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from air_quality.db import (
    HourlyForecast,
    HourlyForecastRun,
    HourlyModelMetric,
    initialize_schema,
    make_engine,
    persist_hourly_evaluation,
    read_hourly_observations,
    seed_hourly_observations,
)
from air_quality.hourly_data import (
    DATA_PATH,
    POLLUTANTS,
    TEST_END,
    TEST_HOURS,
    TEST_START,
    TRAIN_END,
    TRAIN_HOURS,
    TRAIN_START,
    load_hourly_observations,
)
from air_quality.hourly_pipeline import (
    FORECAST_METHOD_VERSION,
    MODEL_NAMES,
    dataset_fingerprint,
    evaluate_hourly,
)


POLLUTANT_LABELS = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "o3": "O₃",
    "no2": "NO₂",
    "so2": "SO₂",
    "co": "CO",
}


def streamlit_database_url() -> str | None:
    try:
        return st.secrets.get("DATABASE_URL")
    except FileNotFoundError:
        return None


@st.cache_resource
def database_engine():
    engine = make_engine(streamlit_database_url())
    initialize_schema(engine)
    seed_hourly_observations(engine, load_hourly_observations(DATA_PATH))
    return engine


def latest_complete_run_id(engine, fingerprint: str, observation_count: int):
    expected_forecasts = len(POLLUTANTS) * len(MODEL_NAMES) * TEST_HOURS
    expected_metrics = len(POLLUTANTS) * len(MODEL_NAMES)
    with Session(engine) as session:
        candidates = session.scalars(
            select(HourlyForecastRun)
            .where(
                HourlyForecastRun.training_start == TRAIN_START,
                HourlyForecastRun.training_end == TRAIN_END,
                HourlyForecastRun.test_start == TEST_START,
                HourlyForecastRun.test_end == TEST_END,
                HourlyForecastRun.observation_count == observation_count,
                HourlyForecastRun.dataset_fingerprint == fingerprint,
                HourlyForecastRun.method_version == FORECAST_METHOD_VERSION,
            )
            .order_by(HourlyForecastRun.id.desc())
        )
        for run in candidates:
            forecast_count = session.scalar(
                select(func.count()).select_from(HourlyForecast).where(
                    HourlyForecast.run_id == run.id
                )
            )
            metric_count = session.scalar(
                select(func.count()).select_from(HourlyModelMetric).where(
                    HourlyModelMetric.run_id == run.id
                )
            )
            if (
                forecast_count == expected_forecasts
                and metric_count == expected_metrics
            ):
                return run.id
    return None


def _read_run(engine, run_id: int):
    with Session(engine) as session:
        run = session.get(HourlyForecastRun, run_id)
        metrics = pd.read_sql(
            select(HourlyModelMetric).where(HourlyModelMetric.run_id == run_id),
            session.connection(),
        )
        forecasts = pd.read_sql(
            select(HourlyForecast)
            .where(HourlyForecast.run_id == run_id)
            .order_by(HourlyForecast.timestamp),
            session.connection(),
        )
    return run, forecasts, metrics


def _train_and_persist(engine, observations, fingerprint: str) -> int:
    evaluation = evaluate_hourly(observations)
    return persist_hourly_evaluation(
        engine,
        evaluation,
        fingerprint,
        observation_count=len(observations),
    )


def _show_coverage(observations: pd.DataFrame) -> None:
    train_mask = (
        (observations["timestamp"] >= TRAIN_START)
        & (observations["timestamp"] < TRAIN_END)
    )
    test_mask = (
        (observations["timestamp"] >= TEST_START)
        & (observations["timestamp"] < TEST_END)
    )
    training_observations = observations.loc[train_mask]
    november_observations = observations.loc[test_mask]
    training_gaps = max(0, TRAIN_HOURS - training_observations["timestamp"].nunique())
    november_gaps = max(0, TEST_HOURS - november_observations["timestamp"].nunique())
    columns = st.columns(3)
    columns[0].metric("Saatlik kaynak kaydı", len(observations))
    columns[1].metric("Eğitim dönemi eksik zaman damgası", training_gaps)
    columns[2].metric("Kasım eksik zaman damgası", november_gaps)
    st.caption(
        f"Eğitim aralığı: {TRAIN_START:%d.%m.%Y %H:%M} – "
        f"{(TRAIN_END - timedelta(hours=1)):%d.%m.%Y %H:%M}. "
        "Eğitimde eksik saatler yalnız eğitim aralığındaki gözlemlerle "
        "doğrusal/zaman interpolasyonu ve uçlarda en yakın eğitim değeriyle doldurulur. "
        "Kasım gerçekleri tahmin girdilerine eklenmez; eksik gerçekler metrik "
        "hesabında hariç tutulur."
    )
    coverage = pd.DataFrame(
        [
            {
                "Kirletici": POLLUTANT_LABELS[target],
                "Eğitimde eksik ölçüm": int(
                    training_observations[target].isna().sum()
                ),
                "Kasım eksik gerçek": int(
                    november_observations[target].isna().sum()
                ),
                "Kasım karşılaştırılan saat": int(
                    november_observations[target].notna().sum()
                ),
            }
            for target in POLLUTANTS
        ]
    )
    st.dataframe(coverage, width="stretch", hide_index=True)


def render_app() -> None:
    st.set_page_config(page_title="İstanbul Aksaray Hava Kalitesi", layout="wide")
    st.title("İstanbul - Aksaray Saatlik Hava Kalitesi Tahmini")
    st.caption(
        "2024–2026 saatlik istasyon verisi · Kasım 2026 holdout değerlendirmesi · "
        "Altı kirletici için tahmin ve gerçek karşılaştırması"
    )

    try:
        engine = database_engine()
        observations = read_hourly_observations(engine)
    except (SQLAlchemyError, RuntimeError, ValueError, OSError) as exc:
        st.error(f"PostgreSQL bağlantısı veya saatlik veri hazırlığı başarısız: {exc}")
        st.info("Hosted PostgreSQL için DATABASE_URL ortam değişkenini yapılandırın.")
        st.stop()

    if observations.empty:
        st.error("PostgreSQL veritabanında saatlik hava kalitesi kaydı bulunamadı.")
        st.stop()

    _show_coverage(observations)
    fingerprint = dataset_fingerprint(observations)
    try:
        run_id = latest_complete_run_id(engine, fingerprint, len(observations))
    except SQLAlchemyError as exc:
        st.error(f"PostgreSQL'den tahmin çalışması okunamadı: {exc}")
        st.stop()
    retrain = st.button(
        "Modelleri yeniden eğit ve Kasım tahminlerini kaydet", type="primary"
    )
    if run_id is None or retrain:
        try:
            with st.spinner(
                "SVR, Random Forest ve LSTM eğitiliyor; sonuçlar PostgreSQL'e yazılıyor..."
            ):
                run_id = _train_and_persist(engine, observations, fingerprint)
        except (SQLAlchemyError, RuntimeError, ValueError, OSError) as exc:
            st.error(f"Tahmin veya PostgreSQL'e kayıt başarısız: {exc}")
            st.stop()
        st.success("Saatlik tahminler ve karşılaştırma metrikleri PostgreSQL'e kaydedildi.")

    if run_id is None:
        st.error("Tamamlanmış bir saatlik tahmin çalışması bulunamadı.")
        st.stop()

    try:
        run, forecasts, metrics = _read_run(engine, run_id)
    except SQLAlchemyError as exc:
        st.error(f"PostgreSQL'den tahmin sonuçları okunamadı: {exc}")
        st.stop()
    if run is None or forecasts.empty or metrics.empty:
        st.error("Son çalışmanın tahmin veya metrik kayıtları eksik.")
        st.stop()

    st.subheader("Model başarım karşılaştırması")
    st.caption(
        f"Eğitim: {TRAIN_START:%d.%m.%Y %H:%M}–"
        f"{(TRAIN_END - timedelta(hours=1)):%d.%m.%Y %H:%M} · "
        f"Test: {TEST_START:%d.%m.%Y %H:%M}–"
        f"{(TEST_END - timedelta(hours=1)):%d.%m.%Y %H:%M} · "
        f"Çalışma zamanı: {run.created_at:%d.%m.%Y %H:%M:%S %Z}"
    )
    metrics["target"] = metrics["target"].map(POLLUTANT_LABELS)
    metrics["model_name"] = metrics["model_name"].replace(
        {"Random Forest": "Random Forest Regressor"}
    )
    metrics = metrics.rename(
        columns={
            "target": "Kirletici",
            "model_name": "Model",
            "mae": "MAE (µg/m³)",
            "rmse": "RMSE (µg/m³)",
            "r2": "R²",
            "sample_count": "Karşılaştırılan saat",
        }
    )
    metrics["MAE (µg/m³)"] = metrics["MAE (µg/m³)"].round(3)
    metrics["RMSE (µg/m³)"] = metrics["RMSE (µg/m³)"].round(3)
    metrics["R²"] = metrics["R²"].round(3)
    st.dataframe(
        metrics[
            [
                "Kirletici",
                "Model",
                "MAE (µg/m³)",
                "RMSE (µg/m³)",
                "R²",
                "Karşılaştırılan saat",
            ]
        ].sort_values(["Kirletici", "MAE (µg/m³)"]),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "MAE, RMSE ve R² her kirletici için Kasım 2026'da tahmin ve gerçek "
        "değeri birlikte bulunan saatler üzerinden hesaplanır. Eğitim/test "
        "aralıkları ayrıdır; Kasım gerçekleri model girdisi değildir. "
        "MAE/RMSE birimi µg/m³, R² birimsizdir."
    )

    st.subheader("Kasım 2026: saatlik tahmin ve gerçek")
    selected_label = st.selectbox("Kirletici", list(POLLUTANT_LABELS.values()))
    selected_target = {
        label: target for target, label in POLLUTANT_LABELS.items()
    }[selected_label]
    plot_data = forecasts.loc[forecasts["target"] == selected_target].copy()
    plot_data["timestamp"] = pd.to_datetime(plot_data["timestamp"])
    chart = plot_data.pivot(
        index="timestamp", columns="model_name", values="prediction"
    )
    actuals = plot_data[["timestamp", "actual"]].drop_duplicates("timestamp")
    chart["Gerçek"] = actuals.set_index("timestamp")["actual"]
    st.line_chart(
        chart,
        y=["Gerçek", "SVR", "Random Forest", "LSTM"],
        x_label="Saat",
        y_label="Konsantrasyon (µg/m³)",
    )
    st.caption(
        "Saatlik kaynak ölçümleri µg/m³ cinsindedir. Kaynaktaki CO dâhil "
        "kirletici birimleri değiştirilmemiştir; gaz birimi varsayımları "
        "gerektirdiğinden bu çalışma AQI/HKİ üretmez."
    )
