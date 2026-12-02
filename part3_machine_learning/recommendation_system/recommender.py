"""
recommender.py - Task 5: travel-time recommendation system.

The data covers a single corridor (I-94), so the system recommends WHEN to travel,
not which route. For a day type, an optional weather condition and a time window,
it combines three sources:

  1. Historical averages   - mean traffic per hour from the cleaned data
  2. Congestion history    - share of those hours above 5,500 vehicles
  3. Model prediction      - the MLflow 'champion' traffic-volume model,
                             averaged over every month and matching weekday

and returns a plain-language recommendation plus the hour to avoid.

Usage (from part3_machine_learning):
    python recommendation_system/recommender.py --day-type weekday
    python recommendation_system/recommender.py --day-type weekday --weather Rain --earliest 6 --latest 20
    python recommendation_system/recommender.py --scenarios      (saves a table of standard scenarios)

print() is used only for the recommendations shown to the user; status goes to the log.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # import common from part3_machine_learning

import common  # noqa: E402

import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger(__name__)

CONGESTION_THRESHOLD = 5500
MIN_HOURS = 30                   # minimum history per hour before a weather-specific average is trusted
CHAMPION_URI = "models:/regression_gradient_boosting@champion"
SCENARIOS = [("weekday", None), ("weekday", "Rain"), ("weekday", "Snow"), ("weekday", "Fog"),
             ("weekend", None), ("weekend", "Rain"), ("weekend", "Snow")]


class RecommendationError(Exception):
    """Invalid request or not enough data to recommend."""


class TravelRecommender:
    def __init__(self):
        self.data = common.load_features()
        mlflow.set_tracking_uri(common.MLFLOW_URI)
        self.model = mlflow.sklearn.load_model(CHAMPION_URI)
        logger.info("Loaded champion model from MLflow: %s", CHAMPION_URI)

    # ------------------------------------------------------------ history
    def _history(self, day_type: str, weather, hours):
        """Hourly history for the day type (holidays excluded), weather-specific when there is enough of it."""
        subset = self.data[self.data["is_weekend"] == (1 if day_type == "weekend" else 0)]
        subset = subset[subset["is_holiday"] == 0]
        note = ""
        if weather:
            weather_rows = subset[subset["weather_main"] == weather]
            counts = weather_rows.groupby("hour").size().reindex(hours, fill_value=0)
            thin = int((counts < MIN_HOURS).sum())
            if thin:
                logger.warning("%s on %ss has fewer than %d recorded hours at %d of the %d hours requested; "
                               "history uses all weather, the model forecast still uses %s",
                               weather, day_type, MIN_HOURS, thin, len(hours), weather)
                note = (f" There is too little {weather.lower()} history for these hours, so the historical "
                        f"figures cover all weather; the model forecast is specific to {weather.lower()}.")
            else:
                subset = weather_rows
        by_hour = subset.groupby("hour")["traffic_volume"].agg(
            average="mean", congested=lambda s: (s > CONGESTION_THRESHOLD).mean(), hours="size")
        return by_hour.reindex(hours), note

    # ------------------------------------------------------------ model
    def _model_prediction(self, day_type: str, weather, hours) -> pd.Series:
        """Average champion-model prediction per hour across all 12 months and the matching weekdays."""
        days = [5, 6] if day_type == "weekend" else [0, 1, 2, 3, 4]
        weather_name = weather or "Clouds"            # most common condition when none is given
        typical = (self.data[self.data["weather_main"] == weather_name]
                   .groupby("month")[common.NUMERIC_FEATURES].median())
        fallback = self.data.groupby("month")[common.NUMERIC_FEATURES].median()
        rows = []
        for month in range(1, 13):
            conditions = typical.loc[month] if month in typical.index else fallback.loc[month]
            for day in days:
                for hour in hours:
                    row = {f"weather_{w}": float(w == weather_name) for w in common.WEATHER_TYPES}
                    row.update({"hour": hour, "day_of_week": day, "month": month,
                                "is_weekend": float(day >= 5), "is_holiday": 0.0})
                    rows.append({**row, **conditions.to_dict()})
        frame = pd.DataFrame(rows)
        frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24)
        frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24)
        frame["dow_sin"] = np.sin(2 * np.pi * frame["day_of_week"] / 7)
        frame["dow_cos"] = np.cos(2 * np.pi * frame["day_of_week"] / 7)
        frame["is_severe_weather"] = float(weather_name in common.SEVERE_WEATHER)
        frame["is_low_visibility"] = float(weather_name in ["Fog", "Mist", "Haze", "Smoke"])
        frame["is_precipitation"] = float(weather_name in ["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"])
        frame["prediction"] = self.model.predict(frame[common.FEATURES].astype(float))
        return frame.groupby("hour")["prediction"].mean()

    # ------------------------------------------------------------ recommend
    def recommend(self, day_type: str, weather=None, earliest: int = 7, latest: int = 17) -> dict:
        if day_type not in ("weekday", "weekend"):
            raise RecommendationError("day type must be 'weekday' or 'weekend'")
        if not 0 <= earliest < latest <= 23:
            raise RecommendationError("earliest and latest must be hours 0-23, earliest before latest")
        if weather:
            weather = weather.strip().title()
            if weather not in common.WEATHER_TYPES:
                raise RecommendationError(f"unknown weather '{weather}'. Options: {', '.join(common.WEATHER_TYPES)}")

        hours = list(range(earliest, latest + 1))
        label = f"{day_type} journey" + (f" in {weather.lower()}" if weather else "")
        window, note = self._history(day_type, weather, hours)
        window["predicted"] = self._model_prediction(day_type, weather, hours)
        # Rank hours on the average of history and model, so neither source alone decides
        window["score"] = (window["average"] + window["predicted"]) / 2
        best, worst = int(window["score"].idxmin()), int(window["score"].idxmax())
        b, w = window.loc[best], window.loc[worst]
        agree = int(window["average"].idxmin()) == int(window["predicted"].idxmin())
        logger.info("Recommendation for %s, %02d:00-%02d:00: best %02d:00, avoid %02d:00 (sources agree: %s)",
                    label, earliest, latest, best, worst, agree)

        text = (f"For a {label} between {earliest:02d}:00 and {latest:02d}:00, consider travelling between "
                f"{best:02d}:00 and {best + 1:02d}:00, when historical traffic averages {b['average']:,.0f} "
                f"vehicles per hour (model forecast {b['predicted']:,.0f}) and congestion occurred in "
                f"{b['congested']:.0%} of those hours. Avoid {worst:02d}:00 to {worst + 1:02d}:00, the busiest "
                f"hour in the window ({w['average']:,.0f} vehicles, congested {w['congested']:.0%} of the time).")
        text += note
        if not agree:
            text += " Note: history and the model rank the quietest hour differently; treat this as a close call."
        return {"scenario": label, "window": f"{earliest:02d}:00-{latest:02d}:00",
                "recommended_hour": f"{best:02d}:00", "historical_average": round(b["average"]),
                "model_forecast": round(b["predicted"]), "congested_share": round(b["congested"], 3),
                "avoid_hour": f"{worst:02d}:00", "avoid_average": round(w["average"]),
                "sources_agree": agree, "recommendation": text}


def main() -> int:
    common.configure_logging("recommender", console=False, append=True)   # the user sees recommendations; status goes to the log
    parser = argparse.ArgumentParser(description="I-94 travel-time recommendation system")
    parser.add_argument("--day-type", choices=["weekday", "weekend"], default="weekday")
    parser.add_argument("--weather", help="Optional, e.g. Clear, Rain, Snow, Fog")
    parser.add_argument("--earliest", type=int, default=7, help="Earliest hour to consider (0-23)")
    parser.add_argument("--latest", type=int, default=17, help="Latest hour to consider (0-23)")
    parser.add_argument("--scenarios", action="store_true", help="Save recommendations for standard scenarios")
    args = parser.parse_args()
    logger.info("Recommender invoked with %s", vars(args))
    try:
        recommender = TravelRecommender()
        if args.scenarios:
            results = [recommender.recommend(day, weather, args.earliest, args.latest) for day, weather in SCENARIOS]
            out = common.RESULTS_DIR / "recommendation_scenarios.csv"
            pd.DataFrame(results).to_csv(out, index=False)
            logger.info("Saved %d scenario recommendations: %s", len(results), out)
            print(f"Saved {len(results)} scenario recommendations to {out}\n")
            for r in results:
                print(r["recommendation"], "\n")
        else:
            print(recommender.recommend(args.day_type, args.weather, args.earliest, args.latest)["recommendation"])
    except RecommendationError as exc:
        logger.error("Invalid request: %s", exc)
        print(f"Error: {exc}")
        return 2
    except Exception:
        logger.error("Recommender failed", exc_info=True)
        return 1
    logger.info("Recommender finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
