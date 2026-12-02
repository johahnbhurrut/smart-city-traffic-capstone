"""
05_fairness_analysis.py - Task 7: evidence for the bias and fairness report.

Measures how unevenly the models' errors fall across conditions and periods,
using the 2018 test data:
  1. Regression (champion traffic model): MAE by weather group, time of day,
     day type and month
  2. Classification (gradient boosting proxy-risk model): precision, recall and
     false-alarm rate by weather group and day type
  3. Data coverage: recorded hours and share of the year, by year
  4. Proxy label: how often each weather group is labelled high risk

Usage:
    python 05_fairness_analysis.py
"""

import logging
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

import common

logger = logging.getLogger(__name__)

WEATHER_GROUP = {
    "Clear": "Fair", "Clouds": "Fair",
    "Mist": "Low visibility", "Haze": "Low visibility", "Smoke": "Low visibility", "Fog": "Low visibility",
    "Drizzle": "Rain", "Rain": "Rain", "Snow": "Severe", "Squall": "Severe", "Thunderstorm": "Severe",
}
TIME_BANDS = ([-1, 5, 9, 14, 18, 23],
              ["Night (0-5)", "Morning peak (6-9)", "Midday (10-14)", "Afternoon peak (15-18)", "Evening (19-23)"])


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["month"].astype(int)
    df["weather_group"] = df["weather_main"].map(WEATHER_GROUP)
    df["time_of_day"] = pd.cut(df["hour"], TIME_BANDS[0], labels=TIME_BANDS[1])   # ordered, so charts run in time order
    df["day_type"] = np.where(df["is_holiday"] == 1, "Holiday", np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))
    return df


def regression_errors(test: pd.DataFrame) -> pd.DataFrame:
    overall = test["abs_error"].mean()
    rows = []
    for dimension in ["weather_group", "time_of_day", "day_type", "month"]:
        g = test.groupby(dimension, observed=True).agg(hours=("abs_error", "size"), mae=("abs_error", "mean"),
                                        avg_traffic=("traffic_volume", "mean"))
        for value, r in g.iterrows():
            rows.append({"dimension": dimension, "group": str(value), "hours": int(r["hours"]),
                         "mae": round(r["mae"], 1), "mae_vs_overall": round(r["mae"] / overall, 2),
                         "error_as_pct_of_traffic": round(100 * r["mae"] / r["avg_traffic"], 1)})
    table = pd.DataFrame(rows)
    worst = table.sort_values("mae_vs_overall", ascending=False).iloc[0]
    logger.info("Regression MAE overall %.1f; highest relative error: %s = %s (MAE %.1f, %.2fx overall)",
                overall, worst["dimension"], worst["group"], worst["mae"], worst["mae_vs_overall"])
    for _, r in table[table["mae_vs_overall"] >= 1.25].iterrows():
        logger.warning("Uneven error: %s '%s' has MAE %.1f, %.2fx overall (%d hours)",
                       r["dimension"], r["group"], r["mae"], r["mae_vs_overall"], r["hours"])
    return table


def classification_errors(test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dimension in ["weather_group", "day_type"]:
        for value, g in test.groupby(dimension):
            tp = int(((g["risk_pred"] == 1) & (g["high_risk"] == 1)).sum())
            fp = int(((g["risk_pred"] == 1) & (g["high_risk"] == 0)).sum())
            fn = int(((g["risk_pred"] == 0) & (g["high_risk"] == 1)).sum())
            negatives = int((g["high_risk"] == 0).sum())
            rows.append({"dimension": dimension, "group": value, "hours": len(g),
                         "positive_rate": round(g["high_risk"].mean(), 3),
                         "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                         "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                         "false_alarm_rate": round(fp / negatives, 3) if negatives else None})
    table = pd.DataFrame(rows)
    logger.info("Classification by weather group: positive rate %s",
                dict(zip(table.loc[table["dimension"] == "weather_group", "group"],
                         table.loc[table["dimension"] == "weather_group", "positive_rate"])))
    return table


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    years = df.groupby(df["date_time"].dt.year).agg(hours=("hour", "size"),
                                                    first=("date_time", "min"), last=("date_time", "max"))
    full = [8784 if y % 4 == 0 else 8760 for y in years.index]
    years["pct_of_year"] = (100 * years["hours"] / full).round(1)
    years["first"], years["last"] = years["first"].dt.date, years["last"].dt.date
    for year, r in years.iterrows():
        (logger.warning if r["pct_of_year"] < 60 else logger.info)(
            "Coverage %d: %d hours (%.1f%% of the year), %s to %s",
            year, r["hours"], r["pct_of_year"], r["first"], r["last"])
    return years.reset_index(names="year")


def plot(reg: pd.DataFrame) -> None:
    parts = [("weather_group", "Weather"), ("time_of_day", "Time of day"), ("day_type", "Day type")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (dim, title) in zip(axes, parts):
        sub = reg[reg["dimension"] == dim]
        colours = ["tab:red" if r >= 1.25 else "tab:blue" for r in sub["mae_vs_overall"]]
        ax.bar(sub["group"], sub["mae"], color=colours)
        ax.axhline(reg.loc[reg["dimension"] == dim, "mae"].mul(
            reg.loc[reg["dimension"] == dim, "hours"]).sum() / reg.loc[reg["dimension"] == dim, "hours"].sum(),
            color="grey", linestyle="--")
        ax.set_title(title)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("MAE on 2018 (vehicles)")
    fig.suptitle("Where the champion traffic model errs most (red = 25% or more above overall MAE)")
    fig.tight_layout()
    fig.savefig(common.FIGURES_DIR / "fairness_error_by_group.png", dpi=150)
    plt.close(fig)
    logger.info("Saved fairness figure: %s", common.FIGURES_DIR / "fairness_error_by_group.png")


def main() -> int:
    common.configure_logging("05_fairness_analysis")
    logger.info("Task 7 fairness analysis started")
    try:
        mlflow.set_tracking_uri(common.MLFLOW_URI)
        df = add_groups(common.load_features())
        _, test = common.chronological_split(df)

        regressor = mlflow.sklearn.load_model("models:/regression_gradient_boosting@champion")
        test["abs_error"] = np.abs(regressor.predict(test[common.FEATURES]) - test["traffic_volume"])
        classifier = joblib.load(common.MODELS_DIR / "classifier_gradient_boosting.joblib")
        test["risk_pred"] = classifier.predict(test[common.FEATURES])

        reg, clf, cov = regression_errors(test), classification_errors(test), coverage(df)
        reg.to_csv(common.RESULTS_DIR / "fairness_regression_errors.csv", index=False)
        clf.to_csv(common.RESULTS_DIR / "fairness_classification_errors.csv", index=False)
        cov.to_csv(common.RESULTS_DIR / "fairness_data_coverage.csv", index=False)
        plot(reg)
        logger.info("Saved fairness tables to %s", common.RESULTS_DIR)
    except Exception:
        logger.error("Fairness analysis failed", exc_info=True)
        return 1
    logger.info("Task 7 fairness analysis finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
