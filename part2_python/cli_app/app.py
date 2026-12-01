"""
app.py - Mini traffic analytics command-line application.

Reads the processed data produced by pipeline.py and answers questions.

Commands:
    python cli_app/app.py query --datetime "2017-06-15 08:00"
    python cli_app/app.py peak --day-type weekday --top 3
    python cli_app/app.py compare
    python cli_app/app.py recommend --day-type weekday --weather Clear --earliest 7 --latest 17

print() is used only for answers shown to the user; status and errors go to the log.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR.parent / "data" / "processed" / "traffic_features.csv"
LOG_FILE = BASE_DIR / "app.log"
MIN_HOURS_FOR_ESTIMATE = 30


class AppError(Exception):
    """A user-facing problem: bad input or missing data."""


def configure_logging() -> None:
    """Entry point for the app: log everything to app.log; the user sees only clean answers and error messages."""
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)


def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise AppError(f"Processed data not found at {DATA_FILE}. Run 'python pipeline.py' first.")
    df = pd.read_csv(DATA_FILE, parse_dates=["date_time"])
    logger.info("Loaded processed data: %d rows", len(df))
    return df


def day_type_mask(df: pd.DataFrame, day_type: str) -> pd.Series:
    return df["is_weekend"] == (1 if day_type == "weekend" else 0)


# ---------------------------------------------------------------- commands
def cmd_query(df: pd.DataFrame, args) -> None:
    try:
        when = pd.to_datetime(args.datetime, format="%Y-%m-%d %H:%M")
    except (ValueError, TypeError) as exc:
        raise AppError(f"Invalid date/time '{args.datetime}'. Use the format YYYY-MM-DD HH:MM, e.g. 2017-06-15 08:00") from exc
    row = df[df["date_time"] == when]
    if row.empty:
        logger.warning("No record found for %s", when)
        print(f"No traffic record exists for {when:%Y-%m-%d %H:%M} (the data has gaps, e.g. Aug 2014 to Jun 2015).")
        return
    r = row.iloc[0]
    print(f"Traffic on {when:%A %d %B %Y, %H:%M}")
    print(f"  Vehicles:     {int(r['traffic_volume']):,}  ({r['congestion_category']} congestion)")
    print(f"  Weather:      {r['weather_main']}")
    print(f"  Temperature:  {r['temp_c']:.1f} degrees Celsius")
    if isinstance(r["holiday"], str):
        print(f"  Holiday:      {r['holiday']}")


def cmd_peak(df: pd.DataFrame, args) -> None:
    hourly = df[day_type_mask(df, args.day_type)].groupby("hour")["traffic_volume"].mean()
    top = hourly.sort_values(ascending=False).head(args.top)
    print(f"Busiest hours on a {args.day_type} (average vehicles per hour):")
    for hour, value in top.items():
        print(f"  {hour:02d}:00 - {hour + 1:02d}:00   {value:,.0f}")


def cmd_compare(df: pd.DataFrame, args) -> None:
    print("Weekday vs weekend traffic")
    for label, flag in [("Weekday", 0), ("Weekend", 1)]:
        part = df[df["is_weekend"] == flag]
        by_hour = part.groupby("hour")["traffic_volume"].mean()
        congested = (part["traffic_volume"] > 5500).mean() * 100
        print(f"  {label}: average {part['traffic_volume'].mean():,.0f} vehicles per hour, "
              f"peak at {by_hour.idxmax():02d}:00 ({by_hour.max():,.0f}), "
              f"congested {congested:.1f}% of hours")


def cmd_recommend(df: pd.DataFrame, args) -> None:
    if not 0 <= args.earliest < args.latest <= 23:
        raise AppError("--earliest and --latest must be hours from 0 to 23, with earliest before latest")
    subset = df[day_type_mask(df, args.day_type)]
    label = f"{args.day_type} journey"
    if args.weather:
        weather = args.weather.strip().title()
        if weather not in set(df["weather_main"]):
            raise AppError(f"Unknown weather '{args.weather}'. Options: {', '.join(sorted(df['weather_main'].unique()))}")
        weather_subset = subset[subset["weather_main"] == weather]
        if len(weather_subset) < MIN_HOURS_FOR_ESTIMATE * 24:
            logger.warning("Only %d %s hours for %s; using all weather instead", len(weather_subset), weather, label)
            print(f"Note: too few {weather} hours for a reliable estimate, so all weather is used.")
        else:
            subset = weather_subset
            label = f"{args.day_type} journey in {weather} weather"

    window = subset[(subset["hour"] >= args.earliest) & (subset["hour"] <= args.latest)]
    by_hour = window.groupby("hour")["traffic_volume"].mean()
    best_hour = int(by_hour.idxmin())
    print(f"For a {label} between {args.earliest:02d}:00 and {args.latest:02d}:00, "
          f"consider travelling between {best_hour:02d}:00 and {best_hour + 1:02d}:00, "
          f"when traffic averages {by_hour.min():,.0f} vehicles per hour.")
    busiest = int(by_hour.idxmax())
    print(f"Avoid {busiest:02d}:00 to {busiest + 1:02d}:00, the busiest hour in that window ({by_hour.max():,.0f}).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="I-94 traffic analytics app")
    sub = parser.add_subparsers(dest="command", required=True)

    q = sub.add_parser("query", help="Traffic, weather and temperature for one hour")
    q.add_argument("--datetime", required=True, help='Format "YYYY-MM-DD HH:MM"')
    q.set_defaults(func=cmd_query)

    p = sub.add_parser("peak", help="Busiest hours of the day")
    p.add_argument("--day-type", choices=["weekday", "weekend"], default="weekday")
    p.add_argument("--top", type=int, default=3)
    p.set_defaults(func=cmd_peak)

    c = sub.add_parser("compare", help="Weekday vs weekend traffic")
    c.set_defaults(func=cmd_compare)

    r = sub.add_parser("recommend", help="Recommended travel time")
    r.add_argument("--day-type", choices=["weekday", "weekend"], default="weekday")
    r.add_argument("--weather", help="Optional, e.g. Clear, Rain, Snow")
    r.add_argument("--earliest", type=int, default=7, help="Earliest hour to consider (0-23)")
    r.add_argument("--latest", type=int, default=17, help="Latest hour to consider (0-23)")
    r.set_defaults(func=cmd_recommend)
    return parser


def main() -> int:
    configure_logging()
    args = build_parser().parse_args()
    arguments = {k: v for k, v in vars(args).items() if k not in ("func", "command")}
    logger.info("Command invoked: %s with arguments %s", args.command, arguments)
    try:
        df = load_data()
        args.func(df, args)
    except AppError as exc:
        logger.error("Command '%s' failed: %s", args.command, exc)
        print(f"Error: {exc}")
        return 2
    logger.info("Command '%s' completed", args.command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
