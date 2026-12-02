"""
01_supervised_models.py - Task 1: supervised machine learning.

Classification: proxy accident risk (high_risk), logistic regression vs gradient boosting.
Regression:     traffic_volume, linear regression vs gradient boosting.

Every run is tracked in MLflow (parameters, metrics, model), and the
metrics are also saved to results/supervised_metrics.csv.

Usage:
    python 01_supervised_models.py
"""

import logging
import sys

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score, root_mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import common

logger = logging.getLogger(__name__)


def make_pipeline(model) -> Pipeline:
    """Scale the continuous weather columns on training data only; pass the rest through."""
    pre = ColumnTransformer(
        [("scale", StandardScaler(), common.NUMERIC_FEATURES)], remainder="passthrough"
    )
    return Pipeline([("prep", pre), ("model", model)])


def classification_models():
    return {
        "logistic_regression": make_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=common.SEED)),
        "gradient_boosting": make_pipeline(
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, learning_rate=0.05,
                                           random_state=common.SEED)),
    }


def regression_models():
    return {
        "linear_regression": make_pipeline(LinearRegression()),
        "gradient_boosting": make_pipeline(
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=common.SEED)),
    }


def track(task: str, name: str, model, params: dict, metrics: dict, X_sample) -> None:
    """Log one fitted model to MLflow."""
    with mlflow.start_run(run_name=f"{task}_{name}"):
        mlflow.set_tags({"task": task, "algorithm": name, "split": f"train<{common.TEST_YEAR}, test={common.TEST_YEAR}"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        signature = infer_signature(X_sample, model.predict(X_sample))
        mlflow.sklearn.log_model(model, name="model", signature=signature,
                                 serialization_format="cloudpickle",
                                 registered_model_name=f"{task}_{name}")
    logger.info("Logged %s %s to MLflow", task, name)


def run_classification(train, test) -> list:
    X_train, y_train = train[common.FEATURES], train["high_risk"]
    X_test, y_test = test[common.FEATURES], test["high_risk"]
    logger.info("Classification target high_risk: train %.1f%% positive, test %.1f%% positive",
                100 * y_train.mean(), 100 * y_test.mean())
    rows = []
    for name, model in classification_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        logger.info("Classification %s: " + ", ".join(f"{k} %.3f" for k in metrics), name, *metrics.values())
        joblib.dump(model, common.MODELS_DIR / f"classifier_{name}.joblib")
        params = {k: v for k, v in model.named_steps["model"].get_params().items()
                  if k in ("class_weight", "max_iter", "learning_rate", "C")}
        params["n_features"] = len(common.FEATURES)
        track("classification", name, model, params, metrics, X_test.head(5))
        rows.append({"task": "classification", "algorithm": name, **metrics})
    majority = 1 - y_test.mean()
    logger.info("Reference: always predicting 'not high risk' would score accuracy %.3f", majority)
    return rows


def run_regression(train, test) -> list:
    X_train, y_train = train[common.FEATURES], train["traffic_volume"]
    X_test, y_test = test[common.FEATURES], test["traffic_volume"]
    rows = []
    for name, model in regression_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics = {
            "mae": mean_absolute_error(y_test, pred),
            "rmse": root_mean_squared_error(y_test, pred),
            "r2": r2_score(y_test, pred),
        }
        logger.info("Regression %s: MAE %.1f, RMSE %.1f, R2 %.3f", name, *metrics.values())
        joblib.dump(model, common.MODELS_DIR / f"regressor_{name}.joblib")
        params = {k: v for k, v in model.named_steps["model"].get_params().items()
                  if k in ("max_iter", "learning_rate", "fit_intercept")}
        params["n_features"] = len(common.FEATURES)
        track("regression", name, model, params, metrics, X_test.head(5))
        rows.append({"task": "regression", "algorithm": name, **metrics})
    return rows


def main() -> int:
    common.configure_logging("01_supervised_models")
    common.set_seeds()
    logger.info("Task 1 supervised models started")
    try:
        for folder in (common.MODELS_DIR, common.RESULTS_DIR, common.MLFLOW_DIR):
            folder.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(common.MLFLOW_URI)
        if mlflow.get_experiment_by_name("smart_city_traffic") is None:
            mlflow.create_experiment("smart_city_traffic", artifact_location=common.MLFLOW_ARTIFACTS)
        mlflow.set_experiment("smart_city_traffic")

        df = common.load_features()
        train, test = common.chronological_split(df)
        rows = run_classification(train, test) + run_regression(train, test)

        results = pd.DataFrame(rows).round(4)
        out = common.RESULTS_DIR / "supervised_metrics.csv"
        results.to_csv(out, index=False)
        logger.info("Saved metrics table: %s", out)
    except Exception:
        logger.error("Task 1 failed", exc_info=True)
        return 1
    logger.info("Task 1 supervised models finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
