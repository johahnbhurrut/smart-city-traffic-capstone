"""
common.py - Shared settings and helpers for every Part 3 script.

Holds the paths, the random seed, the logging setup, the proxy risk label,
the common feature set and the chronological train/test split, so that all
models use exactly the same data and rules.
"""

import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEED = 42
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # no usage data sent from tracking
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")      # no assistant hints in the log
warnings.filterwarnings("ignore", category=DeprecationWarning)   # library deprecation notices, not our code
warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
FEATURES_FILE = BASE_DIR.parent / "part2_python" / "data" / "processed" / "traffic_features.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
LOGS_DIR = BASE_DIR / "logs"
MLFLOW_DIR = BASE_DIR / "mlflow"
MLFLOW_URI = "sqlite:///" + (MLFLOW_DIR / "mlflow.db").as_posix()
MLFLOW_ARTIFACTS = (MLFLOW_DIR / "artifacts").as_uri()

TEST_YEAR = 2018                      # train on 2012-2017, test on 2018

SEVERE_WEATHER = ["Thunderstorm", "Squall", "Snow"]
WEATHER_TYPES = ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist",
                 "Rain", "Smoke", "Snow", "Squall", "Thunderstorm"]

# Common feature set for every supervised model (no traffic_volume: it is the target)
TIME_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_holiday",
                 "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
WEATHER_FEATURES = [f"weather_{w}" for w in WEATHER_TYPES] + [
    "is_severe_weather", "is_low_visibility", "is_precipitation"]
NUMERIC_FEATURES = ["temp_c", "clouds_all", "rain_1h", "snow_1h"]   # scaled inside each model
FEATURES = TIME_FEATURES + WEATHER_FEATURES + NUMERIC_FEATURES


def configure_logging(script_name: str, debug: bool = False, console: bool = True, append: bool = False) -> None:
    """Call once, from the script being run: logs/<script_name>.log, plus the console unless console=False."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(LOGS_DIR / f"{script_name}.log", mode="a" if append else "w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    if console:
        root.addHandler(console_handler)
    root.addHandler(file_handler)
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    for noisy in ["matplotlib", "PIL", "alembic", "urllib3", "git", "tensorflow",
                  "absl", "h5py", "shap", "numba", "httpx", "httpcore"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)


def load_features() -> pd.DataFrame:
    """Load the Part 2 feature file and add the proxy risk label."""
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"{FEATURES_FILE} not found. Run part2_python/pipeline.py first."
        )
    df = pd.read_csv(FEATURES_FILE, parse_dates=["date_time"])
    logger.info("Loaded Part 2 features: %d rows, %d columns", df.shape[0], df.shape[1])
    missing = [c for c in FEATURES + ["traffic_volume", "congestion_category"] if c not in df.columns]
    if missing:
        raise ValueError(f"Feature file is missing columns: {missing}")
    df[FEATURES] = df[FEATURES].astype(float)   # one numeric type for every model input
    return add_proxy_label(df)


def add_proxy_label(df: pd.DataFrame) -> pd.DataFrame:
    """Proxy accident-risk label exactly as defined in the brief (not real accidents)."""
    df = df.copy()
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = df["weather_main"].isin(SEVERE_WEATHER) | (df["is_low_visibility"] == 1)
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Added proxy high_risk label: %d of %d hours positive (%.1f%%)",
                df["high_risk"].sum(), len(df), 100 * df["high_risk"].mean())
    return df


def chronological_split(df: pd.DataFrame):
    """Train on years before TEST_YEAR, test on TEST_YEAR. No shuffling."""
    train = df[df["date_time"].dt.year < TEST_YEAR].copy()
    test = df[df["date_time"].dt.year == TEST_YEAR].copy()
    logger.info("Chronological split: train %d hours (%s to %s), test %d hours (%s to %s)",
                len(train), train["date_time"].min().date(), train["date_time"].max().date(),
                len(test), test["date_time"].min().date(), test["date_time"].max().date())
    return train, test


def set_seeds() -> None:
    np.random.seed(SEED)
