from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from air_quality.aqi import AQI_METHOD_VERSION, UNIT_BASIS_NOTE
from air_quality.dashboard import aqi_metric_chart_data
from air_quality.data import DATA_PATH, POLLUTANTS, load_observations
from air_quality.db import (
    AQIDailyForecast,
    AQIMetric,
    AQIRunMetadata,
    Forecast,
    ForecastRun,
    ModelMetric,
    initialize_schema,
    make_engine,
    read_observations,
    seed_observations,
    session_factory,
)
from air_quality.pipeline import (
    MODEL_NAMES,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    evaluate,
)


st.set_page_config(page_title="Erzurum Hava Kalitesi", layout="wide")
st.title("Erzurum Hava Kalitesi Tahmini")
st.caption(
    "Günlük altı kirletici tahminleri ve tahmini HKİ · Kasım 2026 test dönemi · "
    "Günlük veri olduğundan saatlik/gelecek-24-saat tahmini değildir."
)


def streamlit_database_url() -> str | None:
    try:
        return st.secrets.get("DATABASE_URL")
    except FileNotFoundError:
        return None


@st.cache_resource
def database_engine():
    engine = make_engine(streamlit_database_url())
    initialize_schema(engine)
    seed_observations(engine, load_observations(DATA_PATH))
    return engine


try:
    engine = database_engine()
    observations = read_observations(engine)
except (SQLAlchemyError, RuntimeError, ValueError, OSError) as exc:
    st.error(f"PostgreSQL bağlantısı veya veri hazırlığı başarısız: {exc}")
    st.info("Hosted PostgreSQL için DATABASE_URL ortam değişkenini yapılandırın.")
    st.stop()

SessionFactory = session_factory(engine)
if observations.empty:
    st.error("PostgreSQL veritabanında hava kalitesi kaydı bulunamadı.")
    st.stop()

data_columns = st.columns(2)
data_columns[0].metric("Veritabanındaki günlük kayıt", len(observations))
data_columns[1].metric(
    "Veri aralığı",
    f"{observations['date'].min():%d.%m.%Y} – {observations['date'].max():%d.%m.%Y}",
)


def latest_run_id() -> int | None:
    with SessionFactory() as session:
        return session.scalar(
            select(ForecastRun.id).order_by(ForecastRun.id.desc()).limit(1)
        )


def latest_run_is_complete(run_id: int | None) -> bool:
    if run_id is None:
        return False
    with SessionFactory() as session:
        run = session.get(ForecastRun, run_id)
        if (
            run is None
            or run.training_start != TRAIN_START
            or run.training_end != TRAIN_END
            or run.test_start != TEST_START
            or run.test_end != TEST_END
        ):
            return False
        aqi_metadata = session.get(AQIRunMetadata, run_id)
        if (
            aqi_metadata is None
            or aqi_metadata.method_version != AQI_METHOD_VERSION
        ):
            return False
        forecast_count = session.scalar(
            select(func.count(Forecast.date)).where(
                Forecast.run_id == run_id,
                Forecast.target.in_(POLLUTANTS),
            )
        )
        aqi_forecast_count = session.scalar(
            select(func.count(AQIDailyForecast.date)).where(
                AQIDailyForecast.run_id == run_id
            )
        )
        metric_count = session.scalar(
            select(func.count(ModelMetric.target)).where(
                ModelMetric.run_id == run_id,
                ModelMetric.target.in_(POLLUTANTS),
            )
        )
        aqi_metric_count = session.scalar(
            select(func.count(AQIMetric.model_name)).where(AQIMetric.run_id == run_id)
        )
    expected_forecasts = len(POLLUTANTS) * len(MODEL_NAMES) * 30
    expected_metrics = len(POLLUTANTS) * len(MODEL_NAMES)
    expected_aqi_forecasts = len(MODEL_NAMES) * 30
    return (
        forecast_count == expected_forecasts
        and metric_count == expected_metrics
        and aqi_forecast_count == expected_aqi_forecasts
        and aqi_metric_count == len(MODEL_NAMES)
    )


def train_and_save() -> None:
    with st.spinner(
        "SVR, Random Forest ve LSTM eğitiliyor; Kasım tahminleri kaydediliyor..."
    ):
        result = evaluate(observations)
        with SessionFactory.begin() as session:
            run = ForecastRun(
                training_start=TRAIN_START,
                training_end=TRAIN_END,
                test_start=TEST_START,
                test_end=TEST_END,
            )
            session.add(run)
            session.flush()
            session.add_all(
                [
                    Forecast(run_id=run.id, **row)
                    for row in result.forecasts.to_dict(orient="records")
                ]
            )
            session.add_all(
                [
                    ModelMetric(run_id=run.id, **row)
                    for row in result.metrics.to_dict(orient="records")
                ]
            )
            session.add_all(
                [
                    AQIDailyForecast(run_id=run.id, **row)
                    for row in result.aqi_forecasts.to_dict(orient="records")
                ]
            )
            session.add_all(
                [
                    AQIMetric(run_id=run.id, **row)
                    for row in result.aqi_metrics.to_dict(orient="records")
                ]
            )
            session.add(
                AQIRunMetadata(
                    run_id=run.id,
                    method_version=AQI_METHOD_VERSION,
                    unit_basis_note=UNIT_BASIS_NOTE,
                )
            )
    st.success("Tahminler ve metrikler PostgreSQL'e kaydedildi.")


if not latest_run_is_complete(latest_run_id()):
    train_and_save()

if st.button("Modelleri yeniden eğit ve tahminleri kaydet", type="primary"):
    train_and_save()

run_id = latest_run_id()
if run_id is None:
    st.warning("Henüz tamamlanmış tahmin çalışması bulunmuyor.")
    st.stop()

with Session(engine) as session:
    run = session.get(ForecastRun, run_id)
    metrics = pd.read_sql(
        select(ModelMetric).where(ModelMetric.run_id == run_id),
        session.connection(),
    )
    forecasts = pd.read_sql(
        select(Forecast)
        .where(Forecast.run_id == run_id)
        .order_by(Forecast.date),
        session.connection(),
    )
    aqi_forecasts = pd.read_sql(
        select(AQIDailyForecast)
        .where(AQIDailyForecast.run_id == run_id)
        .order_by(AQIDailyForecast.date, AQIDailyForecast.model_name),
        session.connection(),
    )
    aqi_metrics = pd.read_sql(
        select(AQIMetric).where(AQIMetric.run_id == run_id),
        session.connection(),
    )

if metrics.empty or forecasts.empty or aqi_forecasts.empty or aqi_metrics.empty:
    st.error("Son çalışmanın tahmin, AQI veya metrik kayıtları eksik.")
    st.stop()

aqi_chart_data = aqi_metric_chart_data(aqi_metrics)

st.subheader("Model başarım karşılaştırması")
st.caption(
    f"Eğitim: {TRAIN_START:%d.%m.%Y}–{TRAIN_END:%d.%m.%Y} · "
    f"Test: {TEST_START:%d.%m.%Y}–{TEST_END:%d.%m.%Y} · "
    f"Çalışma zamanı: {run.created_at:%d.%m.%Y %H:%M:%S %Z}"
)
metrics["target"] = metrics["target"].str.upper()
metrics["rank"] = metrics.groupby("target")["mae"].rank(method="min").astype(int)
metrics["target"] = metrics["target"].replace(
    {
        "PM25": "PM2.5",
        "O3": "O₃",
        "NO2": "NO₂",
        "SO2": "SO₂",
    }
)
metrics["model_name"] = metrics["model_name"].replace(
    {"Random Forest": "Random Forest Regressor"}
)
metrics = metrics.rename(
    columns={
        "target": "Hedef",
        "model_name": "Model",
        "mae": "MAE",
        "rmse": "RMSE",
        "r2": "R²",
        "sample_count": "Karşılaştırılan gün",
    }
)
metrics["MAE"] = metrics["MAE"].round(2)
metrics["RMSE"] = metrics["RMSE"].round(2)
metrics["R²"] = metrics["R²"].round(3)
metrics["Sonuç"] = metrics["rank"].map(
    lambda rank: "En başarılı (MAE)" if rank == 1 else ""
)
st.dataframe(
    metrics[
        ["Hedef", "Model", "MAE", "RMSE", "R²", "Karşılaştırılan gün", "Sonuç"]
    ].assign(_rank=metrics["rank"]).sort_values(["Hedef", "_rank", "MAE"]).drop(
        columns="_rank"
    ),
    width="stretch",
    hide_index=True,
)

st.subheader("Kasım 2026: tahmin ve gerçek değerler")
target_labels = {
    "PM2.5": "pm25",
    "PM10": "pm10",
    "O₃": "o3",
    "NO₂": "no2",
    "SO₂": "so2",
    "CO": "co",
}
target_label = st.selectbox("Kirletici", list(target_labels))
target = target_labels[target_label]
plot_data = forecasts.loc[forecasts["target"] == target].copy()
plot_data["date"] = pd.to_datetime(plot_data["date"])
plot_data = plot_data.pivot(index="date", columns="model_name", values="prediction")
actuals = forecasts.loc[
    (forecasts["target"] == target) & forecasts["actual"].notna(),
    ["date", "actual"],
].drop_duplicates("date")
actuals["date"] = pd.to_datetime(actuals["date"])
plot_data["Gerçek"] = actuals.set_index("date")["actual"]
st.line_chart(plot_data, y=["Gerçek", "SVR", "Random Forest", "LSTM"])

st.subheader("Genel HKİ/AQI hata karşılaştırması")
st.caption(
    "Sütunlar genel HKİ için MAE ve RMSE değerlerini aynı HKİ puan ölçeğinde "
    "karşılaştırır. Her iki metrikte de düşük değer daha iyidir; modeller MAE'ye "
    "göre sıralanmıştır."
)
st.bar_chart(
    aqi_chart_data,
    x="Model",
    y=["MAE", "RMSE"],
    stack=False,
    horizontal=False,
    width="stretch",
)
aqi_metrics = aqi_metrics.rename(
    columns={
        "model_name": "Model",
        "mae": "MAE",
        "rmse": "RMSE",
        "r2": "R²",
        "category_accuracy": "Kategori uyumu",
        "sample_count": "Karşılaştırılan gün",
    }
)
aqi_metrics["Model"] = aqi_metrics["Model"].replace(
    {"Random Forest": "Random Forest Regressor"}
)
aqi_metrics["MAE"] = aqi_metrics["MAE"].round(2)
aqi_metrics["RMSE"] = aqi_metrics["RMSE"].round(2)
aqi_metrics["R²"] = aqi_metrics["R²"].round(3)
aqi_metrics["Kategori uyumu"] = (
    aqi_metrics["Kategori uyumu"] * 100
).round(1).astype(str) + "%"
st.dataframe(
    aqi_metrics[
        ["Model", "MAE", "RMSE", "R²", "Kategori uyumu", "Karşılaştırılan gün"]
    ].sort_values("MAE"),
    width="stretch",
    hide_index=True,
)

st.subheader("Günlük genel HKİ/AQI: modeller ve gerçek")
aqi_forecasts["date"] = pd.to_datetime(aqi_forecasts["date"])
aqi_chart = aqi_forecasts.pivot(
    index="date", columns="model_name", values="aqi"
)
aqi_actual = aqi_forecasts[["date", "actual_aqi"]].drop_duplicates("date")
aqi_chart["Gerçek"] = aqi_actual.set_index("date")["actual_aqi"]
st.line_chart(aqi_chart, y=["Gerçek", "SVR", "Random Forest", "LSTM"])

st.subheader("Günlük HKİ kategorileri ve baskın kirletici")
available_dates = sorted(aqi_forecasts["date"].drop_duplicates())
selected_date = st.selectbox(
    "Karşılaştırma günü", available_dates, format_func=lambda value: value.strftime("%d.%m.%Y")
)
selected_aqi = aqi_forecasts.loc[aqi_forecasts["date"] == selected_date].copy()
selected_aqi["Model"] = selected_aqi["model_name"].replace(
    {"Random Forest": "Random Forest Regressor"}
)
selected_aqi["Tahmin kategorisi"] = selected_aqi["category"]
selected_aqi["Gerçek kategori"] = selected_aqi["actual_category"]
selected_aqi["Baskın kirletici"] = selected_aqi["dominant_pollutants"].map(
    lambda pollutants: ", ".join(pollutants)
)
selected_aqi["Gerçek baskın kirletici"] = selected_aqi[
    "actual_dominant_pollutants"
].map(lambda pollutants: ", ".join(pollutants or []))
selected_aqi = selected_aqi.rename(
    columns={"aqi": "Tahmin HKİ", "actual_aqi": "Gerçek HKİ"}
)
st.dataframe(
    selected_aqi[
        [
            "Model",
            "Tahmin HKİ",
            "Tahmin kategorisi",
            "Baskın kirletici",
            "Gerçek HKİ",
            "Gerçek kategori",
            "Gerçek baskın kirletici",
        ]
    ].sort_values("Model"),
    width="stretch",
    hide_index=True,
)

st.caption(
    "HKİ/AQI değerleri gösterim amaçlı tahminlerdir, resmî EPA AQI değildir. "
    f"{UNIT_BASIS_NOTE} "
    "Gazlar EPA kırılma noktalarının beklediği birimlere dönüştürülür. "
    "Günlük ortalamalar EPA'nın tüm kirleticiler için kullandığı saatlik/8/24 saatlik "
    "pencereleri sağlamaz. Eğitim verisi Ocak–Ekim 2026'dır; Kasım yalnızca testtir."
)
