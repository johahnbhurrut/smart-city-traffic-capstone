# Part 3 – Machine Learning and AI: Intelligent Mobility Solution

This folder is the `capstone_part3` deliverable. It turns the cleaned data and features from Parts 1 and 2 into supervised, unsupervised and deep learning models, explains them with SHAP, tracks everything in MLflow, serves the champion model through a FastAPI mock, monitors it for drift, and recommends travel times.

## Accident data: a documented proxy, not real accidents

**No real accident dataset was sourced.** As the brief instructs, the classification task uses a **documented proxy label**: an hour is `high_risk = 1` when its congestion category (quartiles of traffic volume) is High or Severe **and** the weather is severe (Thunderstorm, Squall, Snow) or low visibility (Fog, Mist, Haze, Smoke). 3,133 of 40,575 hours (7.7%) are positive. The label is defined in `common.py` (`add_proxy_label`).

The classifier therefore demonstrates the workflow only. It does **not** predict real accidents, and its high scores reflect a rule built from its own inputs. Rain is excluded from the proxy by definition, so rain hours are never labelled high risk. See `responsible_ai_report.pdf`.

## Structure

```
part3_machine_learning/
├── common.py                     Shared settings: seed, paths, logging, proxy label, features, 2018 test split
├── 01_supervised_models.py       Task 1: classification and regression, two algorithms each
├── 02_unsupervised_learning.py   Task 2: k-means clustering and association rules
├── 03_deep_learning_shap.py      Task 3: LSTM, SHAP on a comparable gradient boosting model
├── 04_mlflow_tracking.py         Tasks 4, 6.1, 6.2: MLflow tuning, model versions, champion alias
├── 05_fairness_analysis.py       Task 7: error distribution across conditions and periods
├── recommendation_system/
│   └── recommender.py            Task 5: travel-time recommendation system
├── deployment/
│   ├── api.py                    Task 6.3: FastAPI service serving the champion model
│   ├── test_api.py               Sample requests without starting a server
│   ├── sample_responses.json     Saved API responses
│   └── api_docs_screenshot.png   Live API response in the browser
├── monitoring/
│   ├── monitor.py                Tasks 6.4, 6.5: drift checks and PASS/ALERT status
│   ├── monitoring_report.csv
│   ├── monitoring_dashboard.png
│   └── status.json
├── mlflow/                       MLflow tracking store (mlflow.db) and artifacts
├── models/                       Saved models (.joblib, .keras)
├── results/                      Metric tables, cluster profiles, rules, SHAP, fairness, versions
├── figures/                      Charts and MLflow screenshots
├── logs/                         One log file per script
├── responsible_ai_report.pdf     Task 7: bias, fairness, governance and sustainability
├── requirements.txt
└── README.md
```

The final capstone report covering every task is `../final_capstone_report.pdf`.

## How to run

Run Part 2 first; Part 3 reads only its output, `../part2_python/data/processed/traffic_features.csv`. Then, from inside `part3_machine_learning`:

```
pip install -r requirements.txt

python 01_supervised_models.py          # creates the MLflow experiment and version 1 of each model
python 02_unsupervised_learning.py
python 03_deep_learning_shap.py
python 04_mlflow_tracking.py            # versions 2-4 and the 'champion' alias
python 05_fairness_analysis.py

python recommendation_system/recommender.py --scenarios
python recommendation_system/recommender.py --day-type weekday --weather Rain --earliest 6 --latest 20

python deployment/test_api.py
uvicorn deployment.api:app              # then open http://127.0.0.1:8000/docs

python monitoring/monitor.py

mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db    # then open http://127.0.0.1:5000
```

Re-running a script adds new MLflow runs and model versions; it does not overwrite earlier ones. The committed MLflow store holds exactly one run of each modelling script (9 runs). Its artifact paths point to the original machine, so a fresh clone should re-run the scripts rather than rely on the stored artifacts.

## Key results (2018 test year)

| Task | Result |
|---|---|
| Classification (proxy risk) | Gradient boosting F1 0.922, precision 0.861, recall 0.992, ROC AUC 0.998; logistic regression F1 0.807 |
| Regression (traffic volume) | Gradient boosting MAE 216.9, R² 0.966; linear regression MAE 805.0, R² 0.735 |
| K-means | k = 6 (silhouette 0.411), six named traffic conditions |
| Association rules | 95 congestion rules; top lift 3.80 |
| LSTM | MAE 169.8, R² 0.984 (previous-hour baseline MAE 588.4) |
| SHAP | Last hour's traffic dominates (1,324 vehicles); temperature barely matters (11) |
| MLflow | 4 versions of the traffic model; version 1 remains champion |
| Monitoring | ALERT in January and April 2018; simulated sensor fault detected |
| Fairness | Error 1.93x overall in severe weather, 1.72x on holidays |

## Design decisions

- **Chronological split:** train 2012–2017, test 2018. A random split would leak neighbouring hours and inflate scores.
- **Shared feature set (27 features):** time, cyclical hour and weekday, holiday flag, weather one-hot and indicators, weather measurements scaled inside each model on training data only.
- **Imbalance:** `class_weight="balanced"`; results lead with precision, recall and F1, because always predicting "not high risk" already scores 0.909 accuracy.
- **SHAP on a surrogate:** the LSTM is hard to explain directly, so SHAP is applied to a gradient boosting model trained on the same next-hour problem, as the brief permits.
- **Advanced technique: MLflow,** chosen because it also covers MLOps experiment tracking and versioning.
- **Monitoring rules:** ALERT when monthly MAE exceeds 1.3x the champion's MLflow MAE, or traffic PSI exceeds 0.25 against the same month of 2017. Temperature drift is reported as WATCH only.

## Logging

Every script uses `logging.getLogger(__name__)`; handlers are configured once, in `common.configure_logging`, called from each entry point. Each script writes `logs/<script>.log` (timestamp | level | module | message). INFO marks milestones, WARNING marks recoverable issues (uneven errors, thin weather history, drift alerts, coverage gaps), ERROR marks failures and rejected input. `print()` is used only for answers shown to users of the recommender and the API test.
