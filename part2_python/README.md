# Part 2 – Python: Reproducible Traffic Analytics Pipeline

This folder is the `capstone_part2` deliverable. It turns the raw Metro Interstate Traffic Volume CSV into a cleaned, one-row-per-hour dataset with machine-learning-ready features, saves four figures, and provides a command-line app for querying the processed data.

## Structure

```
part2_python/
├── pipeline.py               Entry point: load, validate, clean, then call the two modules below
├── feature_engineering.py    Time, weather, scaled and congestion features
├── visualizations.py         Four Matplotlib figures
├── cli_app/
│   ├── app.py                Command-line app (4 commands)
│   └── app.log               Sample app log
├── figures/                  Saved figures (generated)
├── data/processed/           traffic_clean.csv and traffic_features.csv (generated)
├── pipeline.log              Sample pipeline log (generated with --debug)
├── requirements.txt
├── part2_report.pdf          Methodology and findings report
└── README.md
```

The raw input is read from `../part1_data_analytics/sql/Metro_Interstate_Traffic_Volume.csv`, so Parts 1 and 2 use the same source file.

## How to run

From inside `part2_python`:

```
pip install -r requirements.txt
python pipeline.py              # normal run
python pipeline.py --debug      # also log DEBUG detail
python pipeline.py --input other_file.csv
```

Then the app:

```
python cli_app/app.py query --datetime "2017-06-15 08:00"
python cli_app/app.py peak --day-type weekday --top 3
python cli_app/app.py compare
python cli_app/app.py recommend --day-type weekday --weather Snow --earliest 7 --latest 17
```

## Cleaning decisions

| Step | Rule | Rows affected |
|---|---|---|
| Standardise categoricals | Strip whitespace; title case for weather_main, lower case for weather_description; "None" holiday text treated as no holiday | 1,730 descriptions |
| Parse dates | Invalid date_time values dropped | 0 |
| Full duplicates | Dropped | 17 |
| One row per hour | Repeated timestamps (one per weather description, identical volume) merged; most severe weather kept using the ranking Thunderstorm > Squall > Snow > Rain > Drizzle > Fog > Smoke > Haze > Mist > Clouds > Clear; temperature averaged; rain, snow, clouds maximum | 48,187 to 40,575 rows |
| Holiday flag | Raw flag marks only the 00:00 hour; extended to the whole date | 53 to 1,203 hours |
| Temperature | Below 200 Kelvin is impossible; replaced with that month's median (explicit loop by month) | 10 |
| Rainfall | Above 100 mm in one hour is implausible; replaced with that month's median | 1 |
| Traffic | Zero vehicles is a sensor dropout; replaced with the median for the same month and hour | 2 |

The congestion target (`congestion_category`) uses the quartiles of traffic_volume: Low up to 1,249, Medium up to 3,428, High up to 4,952, Severe above.

## Figures

| Figure | Interpretation |
|---|---|
| `01_traffic_by_hour_weekday_weekend.png` | Weekdays show a commuter pattern with two peaks, 7:00 (about 6,060 vehicles) and 16:00 (about 6,240). Weekends have no morning rush: traffic builds to a flat plateau of about 4,400 between 12:00 and 16:00. The two converge after 19:00. |
| `02_traffic_by_weather.png` | Weather shifts traffic only modestly: Clouds is highest (3,617) and Fog lowest (2,654). Squall (1 hour) and Smoke (16 hours) are excluded as too small to average reliably. Part of the gap may reflect when each condition occurs rather than the weather itself. |
| `03_temperature_vs_traffic.png` | Weak relationship (correlation 0.140): traffic spans its full range at almost every temperature. The dense band near zero traffic is night-time hours. The figure is slightly above Part 1's 0.137 because the 10 impossible temperatures are now corrected. |
| `04_traffic_distribution.png` | Hourly traffic has three clusters (night, shoulder hours, daytime), not one bell curve, so the overall average describes few real hours. Congestion above 5,500 vehicles is the right-hand tail, about 15% of hours. |

## Logging

- Every module uses `logging.getLogger(__name__)`. Handlers are configured only in the entry points (`pipeline.py` and `cli_app/app.py`).
- Format: timestamp | level | module | message.
- `pipeline.py` writes to the console and to `pipeline.log` (overwritten each run). `cli_app/app.py` appends to `cli_app/app.log`; the user sees only answers and error messages.
- No `print()` is used for status. `print()` appears only in the app, for answers to the user.

| Level | Used for |
|---|---|
| DEBUG | Internal values: monthly medians used for imputation, scaling means and standard deviations, quartile thresholds. Shown only with `--debug` |
| INFO | Milestones: file loaded with row and column counts, each step completed, shapes before and after feature engineering, each figure saved |
| WARNING | Data changed or something unexpected but recoverable: rows dropped, merged or imputed, with counts and reasons; app queries with no matching record |
| ERROR | The pipeline or a command cannot continue: missing or unreadable file, failed schema check, invalid app input such as a malformed date. Logged without a raw traceback for app users; with `exc_info` in the pipeline |

The committed `pipeline.log` was produced with `--debug`, so it shows DEBUG, INFO and WARNING. The committed `cli_app/app.log` includes an ERROR from a malformed date. To see a pipeline ERROR, run `python pipeline.py --input missing.csv`.
