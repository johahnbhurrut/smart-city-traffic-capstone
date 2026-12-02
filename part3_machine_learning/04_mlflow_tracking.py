"""
04_mlflow_tracking.py - Task 4 (advanced AI technique: MLflow) and Tasks 6.1-6.2.

1. Runs a small, tracked hyperparameter experiment on the traffic-volume
   gradient boosting model. Each configuration is logged to MLflow and
   registered as a new version of 'regression_gradient_boosting'.
2. Marks the best version (lowest 2018 MAE) with the alias 'champion',
   which the deployment API (Step 6) loads.
3. Exports a model version table from the MLflow registry to
   results/model_versions.csv.

Run 01_supervised_models.py first: it creates version 1 of every model.

Usage:
    python 04_mlflow_tracking.py
    mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db     (to browse the results)
"""

import logging
import sys

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import common

logger = logging.getLogger(__name__)

REGISTERED_NAME = "regression_gradient_boosting"

# Version 1 (from 01_supervised_models.py): max_iter 300, learning_rate 0.05, max_leaf_nodes 31
CANDIDATES = [
    {"max_iter": 300, "learning_rate": 0.10, "max_leaf_nodes": 31, "l2_regularization": 0.0},
    {"max_iter": 600, "learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 0.0},
    {"max_iter": 600, "learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 1.0},
]


def build_model(params: dict) -> Pipeline:
    pre = ColumnTransformer([("scale", StandardScaler(), common.NUMERIC_FEATURES)], remainder="passthrough")
    return Pipeline([("prep", pre),
                     ("model", HistGradientBoostingRegressor(random_state=common.SEED, **params))])


def run_experiment(train, test) -> None:
    X_train, y_train = train[common.FEATURES], train["traffic_volume"]
    X_test, y_test = test[common.FEATURES], test["traffic_volume"]
    for i, params in enumerate(CANDIDATES, start=1):
        model = build_model(params).fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics = {"mae": mean_absolute_error(y_test, pred),
                   "rmse": root_mean_squared_error(y_test, pred),
                   "r2": r2_score(y_test, pred)}
        with mlflow.start_run(run_name=f"regression_gradient_boosting_tuning_{i}"):
            mlflow.set_tags({"task": "regression", "algorithm": "gradient_boosting", "stage": "tuning",
                             "split": f"train<{common.TEST_YEAR}, test={common.TEST_YEAR}"})
            mlflow.log_params({**params, "n_features": len(common.FEATURES)})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle",
                                     signature=infer_signature(X_test.head(5), model.predict(X_test.head(5))),
                                     registered_model_name=REGISTERED_NAME)
        logger.info("Tuning run %d %s: MAE %.1f, RMSE %.1f, R2 %.3f", i, params, *metrics.values())


def version_table(client: MlflowClient) -> pd.DataFrame:
    rows = []
    for registered in client.search_registered_models():
        aliases = {}
        for alias, version in (registered.aliases or {}).items():
            aliases.setdefault(str(version), []).append(alias)
        for v in client.search_model_versions(f"name='{registered.name}'"):
            run = client.get_run(v.run_id)
            m, p = run.data.metrics, run.data.params
            rows.append({
                "model": registered.name, "version": int(v.version),
                "aliases": ", ".join(aliases.get(str(v.version), [])),
                "created_utc": pd.to_datetime(v.creation_timestamp, unit="ms").strftime("%Y-%m-%d %H:%M"),
                "run_name": run.info.run_name,
                "params": ", ".join(f"{k}={p[k]}" for k in ("max_iter", "learning_rate", "max_leaf_nodes",
                                                            "l2_regularization", "class_weight") if k in p),
                **{k: round(m[k], 4) for k in ("mae", "rmse", "r2", "accuracy", "precision",
                                               "recall", "f1", "roc_auc") if k in m},
            })
    return pd.DataFrame(rows).sort_values(["model", "version"]).reset_index(drop=True)


def set_champion(client: MlflowClient) -> int:
    versions = client.search_model_versions(f"name='{REGISTERED_NAME}'")
    best = min(versions, key=lambda v: client.get_run(v.run_id).data.metrics["mae"])
    client.set_registered_model_alias(REGISTERED_NAME, "champion", best.version)
    mae = client.get_run(best.run_id).data.metrics["mae"]
    logger.info("Alias 'champion' set to %s version %s (lowest MAE %.1f of %d versions)",
                REGISTERED_NAME, best.version, mae, len(versions))
    return int(best.version)


def main() -> int:
    common.configure_logging("04_mlflow_tracking")
    common.set_seeds()
    logger.info("Task 4 MLflow tracking and model versioning started")
    try:
        common.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(common.MLFLOW_URI)
        if mlflow.get_experiment_by_name("smart_city_traffic") is None:
            raise RuntimeError("No MLflow experiment found. Run 01_supervised_models.py first.")
        mlflow.set_experiment("smart_city_traffic")
        client = MlflowClient()

        df = common.load_features()
        train, test = common.chronological_split(df)
        run_experiment(train, test)
        set_champion(client)

        table = version_table(client)
        out = common.RESULTS_DIR / "model_versions.csv"
        table.to_csv(out, index=False)
        logger.info("Saved model version table (%d versions across %d registered models): %s",
                    len(table), table["model"].nunique(), out)
        runs = mlflow.search_runs(experiment_names=["smart_city_traffic"])
        logger.info("MLflow experiment 'smart_city_traffic' now holds %d runs", len(runs))
    except Exception:
        logger.error("Task 4 failed", exc_info=True)
        return 1
    logger.info("Task 4 MLflow tracking and model versioning finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
