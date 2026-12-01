"""
feature_engineering.py - Build ML-ready features from the cleaned hourly data.

No logging handlers are configured here: messages go to whichever entry point
(pipeline.py) configured logging.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEVERE_WEATHER = ["Thunderstorm", "Squall", "Snow"]
LOW_VISIBILITY_WEATHER = ["Fog", "Mist", "Haze", "Smoke"]
PRECIPITATION_WEATHER = ["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek          # 0 = Monday
    df["month"] = df["date_time"].dt.month
    df["year"] = df["date_time"].dt.year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = df["holiday"].notna().astype(int)
    # Cyclical encodings: 23:00 sits next to 00:00, Sunday next to Monday
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    logger.info("Added time features: hour, day_of_week, month, year, is_weekend, is_holiday, cyclical hour and weekday")
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df["is_severe_weather"] = df["weather_main"].isin(SEVERE_WEATHER).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY_WEATHER).astype(int)
    df["is_precipitation"] = df["weather_main"].isin(PRECIPITATION_WEATHER).astype(int)
    dummies = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)
    df = pd.concat([df, dummies], axis=1)
    logger.info("Added weather features: 3 indicators and %d one-hot weather columns", dummies.shape[1])
    return df


def add_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    df["temp_c"] = df["temp"] - 273.15
    for col in ["temp_c", "clouds_all", "rain_1h"]:
        mean, std = df[col].mean(), df[col].std()
        logger.debug("%s standardisation: mean %.3f, standard deviation %.3f", col, mean, std)
        df[f"{col}_scaled"] = (df[col] - mean) / std
    logger.info("Added standardised features: temp_c_scaled, clouds_all_scaled, rain_1h_scaled")
    return df


def add_congestion_category(df: pd.DataFrame) -> pd.DataFrame:
    """Data-driven target: quartiles of traffic_volume -> Low, Medium, High, Severe."""
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    logger.debug("Congestion quartile thresholds: q1 %.1f, q2 %.1f, q3 %.1f", q1, q2, q3)
    df["congestion_category"] = pd.cut(
        df["traffic_volume"],
        bins=[-np.inf, q1, q2, q3, np.inf],
        labels=["Low", "Medium", "High", "Severe"],
    ).astype(str)
    counts = df["congestion_category"].value_counts().to_dict()
    logger.debug("Congestion category counts: %s", counts)
    logger.info("Added congestion_category from traffic_volume quartiles")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Feature engineering input shape: %d rows, %d columns", df.shape[0], df.shape[1])
    df = df.copy()
    df = add_time_features(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_congestion_category(df)
    logger.info("Feature engineering output shape: %d rows, %d columns", df.shape[0], df.shape[1])
    return df
