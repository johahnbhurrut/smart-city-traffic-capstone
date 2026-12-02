"""
api.py - Task 6.3: FastAPI deployment mock-up.

Serves the MLflow 'champion' traffic-volume model. Accepts the conditions for one
hour and returns the predicted traffic volume and its congestion category.

Start the server (from part3_machine_learning):
    uvicorn deployment.api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.

Endpoints:
    GET  /health    - is the service up, and which model version is loaded
    POST /predict   - predicted traffic for one hour
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # import common from part3_machine_learning

import common  # noqa: E402

import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_NAME = "regression_gradient_boosting"
MODEL_ALIAS = "champion"
# Congestion bands: quartiles of hourly traffic from the Part 2 feature file
QUARTILES = (1249, 3428, 4952)
LOW_VISIBILITY = ["Fog", "Mist", "Haze", "Smoke"]
PRECIPITATION = ["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"]


class TrafficRequest(BaseModel):
    date_time: datetime = Field(..., description="Hour to predict, e.g. 2018-10-01T08:00:00",
                                examples=["2018-10-01T08:00:00"])
    weather: str = Field("Clear", description="One of: " + ", ".join(common.WEATHER_TYPES), examples=["Rain"])
    temp_c: float = Field(15.0, ge=-45, le=45, description="Temperature in degrees Celsius")
    clouds_all: float = Field(40.0, ge=0, le=100, description="Cloud cover, %")
    rain_1h: float = Field(0.0, ge=0, le=100, description="Rain in the hour, mm")
    snow_1h: float = Field(0.0, ge=0, le=100, description="Snow in the hour, mm")
    is_holiday: bool = False

    @field_validator("weather")
    @classmethod
    def known_weather(cls, value: str) -> str:
        value = value.strip().title()
        if value not in common.WEATHER_TYPES:
            raise ValueError(f"unknown weather '{value}'; options: {', '.join(common.WEATHER_TYPES)}")
        return value


class TrafficResponse(BaseModel):
    date_time: datetime
    predicted_traffic_volume: int
    congestion_category: str
    model: str


def configure() -> tuple:
    common.configure_logging("api", console=True, append=True)
    mlflow.set_tracking_uri(common.MLFLOW_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    logger.info("API loaded %s version %s (alias '%s')", MODEL_NAME, version, MODEL_ALIAS)
    return model, f"{MODEL_NAME} v{version} ({MODEL_ALIAS})"


MODEL, MODEL_LABEL = configure()
app = FastAPI(title="I-94 Traffic Prediction API (mock deployment)",
              description="Predicts hourly traffic volume on the I-94 corridor using the MLflow champion model.")


def to_features(req: TrafficRequest) -> pd.DataFrame:
    hour, dow, month = req.date_time.hour, req.date_time.weekday(), req.date_time.month
    row = {f"weather_{w}": float(w == req.weather) for w in common.WEATHER_TYPES}
    row.update({
        "hour": hour, "day_of_week": dow, "month": month,
        "is_weekend": float(dow >= 5), "is_holiday": float(req.is_holiday),
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
        "is_severe_weather": float(req.weather in common.SEVERE_WEATHER),
        "is_low_visibility": float(req.weather in LOW_VISIBILITY),
        "is_precipitation": float(req.weather in PRECIPITATION),
        "temp_c": req.temp_c, "clouds_all": req.clouds_all, "rain_1h": req.rain_1h, "snow_1h": req.snow_1h,
    })
    return pd.DataFrame([row])[common.FEATURES].astype(float)


def category(volume: float) -> str:
    q1, q2, q3 = QUARTILES
    return "Low" if volume <= q1 else "Medium" if volume <= q2 else "High" if volume <= q3 else "Severe"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_LABEL}


@app.post("/predict", response_model=TrafficResponse)
def predict(req: TrafficRequest) -> TrafficResponse:
    try:
        volume = max(0.0, float(MODEL.predict(to_features(req))[0]))
    except Exception as exc:
        logger.error("Prediction failed for %s", req.model_dump(), exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
    result = TrafficResponse(date_time=req.date_time, predicted_traffic_volume=round(volume),
                             congestion_category=category(volume), model=MODEL_LABEL)
    logger.info("Prediction %s %s -> %d vehicles (%s)", req.date_time.isoformat(), req.weather,
                result.predicted_traffic_volume, result.congestion_category)
    return result
