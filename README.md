# Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility

NUS AI, ML and Data Science capstone project. It analyses hourly traffic on westbound I-94 near Minneapolis–St Paul (October 2012 to September 2018) and builds it into a monitored decision tool for a smart-city mobility team.

**Final report:** [`final_capstone_report.pdf`](final_capstone_report.pdf)

## Structure

| Folder | Part | Contents |
|---|---|---|
| [`part1_data_analytics/`](part1_data_analytics) | Part 1: Data analytics | SQLite queries and database, statistics and probability workbooks, Power BI dashboard, insights report |
| [`part2_python/`](part2_python) | Part 2: Python pipeline | Logged cleaning and feature pipeline, figures, command-line app, report ([README](part2_python/README.md)) |
| [`part3_machine_learning/`](part3_machine_learning) | Part 3: Machine learning and AI | Supervised, unsupervised and deep learning models, SHAP, MLflow, recommender, FastAPI mock, monitoring, responsible AI report ([README](part3_machine_learning/README.md)) |

Each part builds on the previous one. All three use the same rule: the raw file's repeated hours are collapsed to one row per hour, keeping the most severe weather (48,204 rows to 40,575 hours), so their numbers agree.

## Accident data

No real accident dataset was sourced. Part 3's classification model uses the **documented proxy label** defined in the brief (High or Severe congestion together with severe or low-visibility weather). It demonstrates the workflow and does not predict real accidents. See [`part3_machine_learning/README.md`](part3_machine_learning/README.md) and [`part3_machine_learning/responsible_ai_report.pdf`](part3_machine_learning/responsible_ai_report.pdf).

## Reproduce end to end

1. **Part 1:** open `part1_data_analytics/sql/Task1_queries.sql` against `Traffic Volume_RAW.db` in DB Browser for SQLite; open the Excel workbooks and the Power BI file.
2. **Part 2:** from `part2_python`, run `pip install -r requirements.txt`, then `python pipeline.py`.
3. **Part 3:** from `part3_machine_learning`, run `pip install -r requirements.txt`, then the numbered scripts in order, as listed in its README.

Tested with Python 3.13 (Anaconda) on Windows.

## Key findings

- Time of day drives traffic; weather is a secondary factor. Weekday traffic peaks at 16:00 (6,241 vehicles) and 7:00 (6,061).
- The champion gradient boosting model predicts 2018 hourly traffic with MAE 216.9 and R² 0.966; an LSTM using the previous 24 hours reaches MAE 169.8.
- The recommender advises weekday travel between 10:00 and 11:00 and avoiding 16:00–17:00, congested 94% of the time.
- Monitoring flagged January and April 2018, when snow pushed error above the alert threshold.
- Model error is 1.93 times the overall level in severe weather and 1.72 times on holidays: the conditions that matter most.
