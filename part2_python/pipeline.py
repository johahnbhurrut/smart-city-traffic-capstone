"""
pipeline.py - Entry point for the Part 2 traffic analytics pipeline.

Stages:
    1. Load the raw CSV
    2. Validate the schema
    3. Clean the data (each step logged separately)
    4. Engineer features        (feature_engineering.py)
    5. Save figures             (visualizations.py)

Usage:
    python pipeline.py                 # normal run (INFO and above)
    python pipeline.py --debug         # also show DEBUG messages
    python pipeline.py --input path/to/file.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import feature_engineering
import visualizations

# Module logger - never the root logger
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR.parent / "part1_data_analytics" / "sql" / "Metro_Interstate_Traffic_Volume.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEAN_FILE = PROCESSED_DIR / "traffic_clean.csv"
FEATURES_FILE = PROCESSED_DIR / "traffic_features.csv"
LOG_FILE = BASE_DIR / "pipeline.log"

EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]

# Most severe first. Used to keep one weather value per hour.
WEATHER_SEVERITY = {
    "Thunderstorm": 11, "Squall": 10, "Snow": 9, "Rain": 8, "Drizzle": 7,
    "Fog": 6, "Smoke": 5, "Haze": 4, "Mist": 3, "Clouds": 2, "Clear": 1,
}

# Physical plausibility limits
MIN_PLAUSIBLE_TEMP_K = 200.0      # about -73 degrees Celsius
MAX_PLAUSIBLE_RAIN_MM = 100.0     # mm in one hour


class PipelineError(Exception):
    """Raised when the pipeline cannot continue."""


def configure_logging(debug: bool) -> None:
    """Configure handlers here only (entry point): console and pipeline.log."""
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(console)
    root.addHandler(file_handler)
    # Keep third-party libraries quiet
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


# ---------------------------------------------------------------- load
def load_raw(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise PipelineError(f"Raw file not found: {path}") from exc
    except pd.errors.EmptyDataError as exc:
        raise PipelineError(f"Raw file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise PipelineError(f"Raw file could not be parsed: {path}") from exc
    logger.info("Loaded raw file %s: %d rows, %d columns", path.name, df.shape[0], df.shape[1])
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise PipelineError(f"Schema validation failed, missing columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        logger.warning("Schema has %d unexpected columns (kept): %s", len(extra), extra)
    logger.info("Schema validated: all %d expected columns present", len(EXPECTED_COLUMNS))


# ---------------------------------------------------------------- clean
def standardise_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, func in [("weather_main", str.title), ("weather_description", str.lower)]:
        before = df[col].copy()
        df[col] = df[col].astype(str).str.strip().map(func)
        changed = int((before != df[col]).sum())
        if changed:
            logger.warning("Standardised %d values in %s (whitespace/case)", changed, col)
        else:
            logger.info("Checked %s: no inconsistent values", col)

    # "None" text means no holiday
    df["holiday"] = df["holiday"].replace("None", np.nan)
    unknown = sorted(set(df["weather_main"]) - set(WEATHER_SEVERITY))
    if unknown:
        raise PipelineError(f"Unknown weather_main values: {unknown}")
    logger.info("Validated weather_main: all values in the %d known categories", len(WEATHER_SEVERITY))
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    bad = int(df["date_time"].isna().sum())
    if bad:
        logger.warning("Dropped %d rows with unparseable date_time", bad)
        df = df.dropna(subset=["date_time"])
    else:
        logger.info("Parsed date_time: all %d values valid", len(df))
    logger.info("Date range: %s to %s", df["date_time"].min(), df["date_time"].max())
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d fully duplicated rows", dropped)
    else:
        logger.info("No fully duplicated rows found")
    return df


def collapse_to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """One row per hour: repeated timestamps differ only by weather description."""
    before = len(df)
    df = df.copy()
    df["severity_rank"] = df["weather_main"].map(WEATHER_SEVERITY)
    hourly = df.groupby("date_time", as_index=False).agg(
        holiday=("holiday", "first"),
        temp=("temp", "mean"),
        rain_1h=("rain_1h", "max"),
        snow_1h=("snow_1h", "max"),
        clouds_all=("clouds_all", "max"),
        severity_rank=("severity_rank", "max"),
        traffic_volume=("traffic_volume", "max"),
    )
    reverse = {v: k for k, v in WEATHER_SEVERITY.items()}
    hourly["weather_main"] = hourly["severity_rank"].map(reverse)
    logger.warning(
        "Collapsed %d rows to %d hourly rows (%d repeated-hour rows merged, most severe weather kept)",
        before, len(hourly), before - len(hourly),
    )
    if not hourly["date_time"].is_unique:
        raise PipelineError("date_time is not unique after hourly collapse")
    return hourly


def fill_holiday_dates(df: pd.DataFrame) -> pd.DataFrame:
    """The raw holiday flag marks only the 00:00 hour; extend it to the whole date."""
    df = df.copy()
    flagged_before = int(df["holiday"].notna().sum())
    dates = df["date_time"].dt.date
    holiday_by_date = df.dropna(subset=["holiday"]).groupby(dates)["holiday"].first()
    df["holiday"] = dates.map(holiday_by_date)
    flagged_after = int(df["holiday"].notna().sum())
    logger.warning(
        "Extended holiday flag to full dates: %d flagged hours before, %d after (%d holiday dates)",
        flagged_before, flagged_after, len(holiday_by_date),
    )
    return df


def impute_by_month(df: pd.DataFrame, column: str, bad_mask: pd.Series, reason: str) -> pd.DataFrame:
    """Replace flagged values with the median of valid values in the same month (explicit loop)."""
    df = df.copy()
    count = int(bad_mask.sum())
    if count == 0:
        logger.info("Checked %s for %s: none found", column, reason)
        return df
    months = df["date_time"].dt.month
    for month in sorted(months[bad_mask].unique()):
        valid = df.loc[(months == month) & ~bad_mask, column]
        median_value = float(valid.median())
        rows = (months == month) & bad_mask
        logger.debug("%s month %d median used for imputation: %.2f", column, month, median_value)
        df.loc[rows, column] = median_value
    logger.warning("Imputed %d %s values (%s) with the monthly median", count, column, reason)
    return df


def impute_traffic_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Zero vehicles on an interstate is a sensor dropout: use the median for that month and hour."""
    df = df.copy()
    bad = df["traffic_volume"] == 0
    count = int(bad.sum())
    if count == 0:
        logger.info("Checked traffic_volume for zero readings: none found")
        return df
    months = df["date_time"].dt.month
    hours = df["date_time"].dt.hour
    for idx in df.index[bad]:
        same_slot = (months == months[idx]) & (hours == hours[idx]) & ~bad
        median_value = int(round(df.loc[same_slot, "traffic_volume"].median()))
        logger.debug("traffic_volume at %s imputed with month-hour median %d", df.at[idx, "date_time"], median_value)
        df.at[idx, "traffic_volume"] = median_value
    logger.warning("Imputed %d zero traffic_volume readings (sensor dropout) with the month-hour median", count)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = standardise_categoricals(df)
    df = parse_dates(df)
    df = remove_duplicates(df)
    df = collapse_to_hourly(df)
    df = fill_holiday_dates(df)
    df = impute_by_month(df, "temp", df["temp"] < MIN_PLAUSIBLE_TEMP_K,
                         f"below {MIN_PLAUSIBLE_TEMP_K:.0f} Kelvin, physically impossible")
    df = impute_by_month(df, "rain_1h", df["rain_1h"] > MAX_PLAUSIBLE_RAIN_MM,
                         f"above {MAX_PLAUSIBLE_RAIN_MM:.0f} mm in one hour, physically implausible")
    df = impute_traffic_zeros(df)
    logger.info("Cleaning complete: %d rows, %d columns", df.shape[0], df.shape[1])
    return df


# ---------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description="Traffic analytics pipeline")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to the raw CSV")
    parser.add_argument("--debug", action="store_true", help="Show DEBUG messages")
    args = parser.parse_args()

    configure_logging(args.debug)
    logger.info("Pipeline started")
    try:
        raw = load_raw(args.input)
        validate_schema(raw)
        cleaned = clean(raw)

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(CLEAN_FILE, index=False)
        logger.info("Saved cleaned data: %s", CLEAN_FILE)

        features = feature_engineering.engineer_features(cleaned)
        features.to_csv(FEATURES_FILE, index=False)
        logger.info("Saved feature data: %s", FEATURES_FILE)

        visualizations.create_all(features, BASE_DIR / "figures")
    except Exception:
        logger.error("Pipeline failed and stopped", exc_info=True)
        return 1
    logger.info("Pipeline finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
