"""
visualizations.py - Matplotlib figures of traffic patterns, saved to disk.
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to file without opening windows
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def plot_hourly_weekday_weekend(df: pd.DataFrame, out_dir: Path) -> None:
    pivot = df.groupby(["hour", "is_weekend"])["traffic_volume"].mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(pivot.index, pivot[0], marker="o", label="Weekday")
    ax.plot(pivot.index, pivot[1], marker="o", label="Weekend")
    ax.set(title="Average traffic volume by hour: weekday vs weekend",
           xlabel="Hour of day", ylabel="Average vehicles per hour", xticks=range(0, 24))
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, out_dir / "01_traffic_by_hour_weekday_weekend.png")


def plot_weather(df: pd.DataFrame, out_dir: Path) -> None:
    stats = df.groupby("weather_main")["traffic_volume"].agg(["mean", "count"])
    stats = stats[stats["count"] >= 30].sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(stats.index, stats["mean"])
    for i, (mean, count) in enumerate(zip(stats["mean"], stats["count"])):
        ax.text(mean + 20, i, f"{mean:,.0f}  (n={count:,})", va="center", fontsize=8)
    ax.set(title="Average traffic volume by weather (conditions with at least 30 hours)",
           xlabel="Average vehicles per hour")
    _save(fig, out_dir / "02_traffic_by_weather.png")


def plot_temperature(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    hb = ax.hexbin(df["temp_c"], df["traffic_volume"], gridsize=40, cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="Number of hours")
    corr = df["temp_c"].corr(df["traffic_volume"])
    ax.set(title=f"Temperature vs traffic volume (correlation {corr:.3f})",
           xlabel="Temperature (degrees Celsius)", ylabel="Vehicles per hour")
    _save(fig, out_dir / "03_temperature_vs_traffic.png")


def plot_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["traffic_volume"], bins=50)
    ax.axvline(5500, color="red", linestyle="--", label="Congestion threshold (5,500)")
    ax.set(title="Distribution of hourly traffic volume",
           xlabel="Vehicles per hour", ylabel="Number of hours")
    ax.legend()
    _save(fig, out_dir / "04_traffic_distribution.png")


def create_all(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_hourly_weekday_weekend(df, out_dir)
    plot_weather(df, out_dir)
    plot_temperature(df, out_dir)
    plot_distribution(df, out_dir)
    logger.info("All figures saved to %s", out_dir)
