"""
03_deep_learning_shap.py - Task 3: deep learning with explainability.

1. LSTM that predicts next-hour traffic volume from the previous 24 hours.
   Sequences are built only from unbroken runs of hourly data, so no window
   spans a gap in the record. Train on 2012-2017, test on 2018.
2. SHAP on a gradient-boosting model trained on the same next-hour problem
   (the brief allows a comparable tree model because an LSTM is hard to explain).

Usage:
    python 03_deep_learning_shap.py
"""

import logging
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow start-up messages
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")     # repeatable results on CPU

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from tensorflow import keras

import common

logger = logging.getLogger(__name__)

WINDOW = 24                    # hours of history fed to the LSTM
STEP_FEATURES = ["traffic_scaled", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                 "is_holiday", "temp_scaled", "is_precipitation"]
EPOCHS = 15
BATCH_SIZE = 256
LSTM_UNITS = 32
SHAP_SAMPLE = 1000


# ---------------------------------------------------------------- sequences
def add_step_features(df: pd.DataFrame, train_mask: pd.Series):
    """Scale traffic and temperature with training-period statistics only."""
    df = df.copy()
    t_mean, t_std = df.loc[train_mask, "traffic_volume"].mean(), df.loc[train_mask, "traffic_volume"].std()
    c_mean, c_std = df.loc[train_mask, "temp_c"].mean(), df.loc[train_mask, "temp_c"].std()
    df["traffic_scaled"] = (df["traffic_volume"] - t_mean) / t_std
    df["temp_scaled"] = (df["temp_c"] - c_mean) / c_std
    logger.debug("Traffic scaling from training data: mean %.1f, standard deviation %.1f", t_mean, t_std)
    return df, t_mean, t_std


def build_sequences(df: pd.DataFrame):
    """24-hour windows inside unbroken hourly runs; the target is the next hour."""
    new_run = df["date_time"].diff() != pd.Timedelta(hours=1)
    run_id = new_run.cumsum()
    logger.info("Record has %d breaks in hourly continuity; windows never cross a break", int(new_run.sum()) - 1)
    values = df[STEP_FEATURES].to_numpy(dtype="float32")
    target = df["traffic_scaled"].to_numpy(dtype="float32")
    dates = df["date_time"].to_numpy()
    X, y, target_dates = [], [], []
    for _, idx in df.groupby(run_id).indices.items():
        if len(idx) <= WINDOW:
            continue
        for end in range(WINDOW, len(idx)):
            X.append(values[idx[end - WINDOW:end]])
            y.append(target[idx[end]])
            target_dates.append(dates[idx[end]])
    X, y, target_dates = np.array(X), np.array(y), pd.to_datetime(np.array(target_dates))
    logger.info("Built %d sequences of %d hours x %d features", len(X), WINDOW, len(STEP_FEATURES))
    return X, y, target_dates


# ---------------------------------------------------------------- LSTM
def train_lstm(X_train, y_train):
    keras.utils.set_random_seed(common.SEED)
    model = keras.Sequential([
        keras.Input(shape=(WINDOW, len(STEP_FEATURES))),
        keras.layers.LSTM(LSTM_UNITS),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    # validation_split takes the LAST 10% of training sequences (late 2017), keeping time order
    history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                        validation_split=0.1, callbacks=[stop], verbose=0)
    for epoch, (loss, val) in enumerate(zip(history.history["loss"], history.history["val_loss"]), start=1):
        logger.debug("Epoch %d: training loss %.4f, validation loss %.4f", epoch, loss, val)
    logger.info("LSTM trained for %d epochs (maximum %d, early stopping on validation loss; best %.4f)",
                len(history.history["loss"]), EPOCHS, min(history.history["val_loss"]))
    return model, history


def evaluate(y_true, y_pred) -> dict:
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": root_mean_squared_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred)}


# ---------------------------------------------------------------- SHAP
def surrogate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same next-hour problem in tabular form: recent traffic lags plus the hour's context."""
    out = df.copy()
    run_id = (out["date_time"].diff() != pd.Timedelta(hours=1)).cumsum()
    grouped = out.groupby(run_id)["traffic_volume"]
    for lag in (1, 2, 3, 24):
        out[f"traffic_lag_{lag}h"] = grouped.shift(lag)
    return out.dropna(subset=["traffic_lag_1h", "traffic_lag_2h", "traffic_lag_3h", "traffic_lag_24h"])


def run_shap(df: pd.DataFrame) -> pd.DataFrame:
    data = surrogate_features(df)
    cols = ["traffic_lag_1h", "traffic_lag_2h", "traffic_lag_3h", "traffic_lag_24h"] + common.FEATURES
    train = data[data["date_time"].dt.year < common.TEST_YEAR]
    test = data[data["date_time"].dt.year == common.TEST_YEAR]
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=common.SEED)
    model.fit(train[cols], train["traffic_volume"])
    metrics = evaluate(test["traffic_volume"], model.predict(test[cols]))
    logger.info("Surrogate gradient boosting (same next-hour problem): MAE %.1f, RMSE %.1f, R2 %.3f",
                *metrics.values())

    sample = test[cols].sample(SHAP_SAMPLE, random_state=common.SEED)
    explainer = shap.TreeExplainer(model)
    values = explainer(sample)
    importance = (pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(values.values).mean(axis=0)})
                    .sort_values("mean_abs_shap", ascending=False).round(1).reset_index(drop=True))
    importance.to_csv(common.RESULTS_DIR / "shap_feature_importance.csv", index=False)
    for _, r in importance.head(5).iterrows():
        logger.info("SHAP: %s shifts predictions by %.0f vehicles on average", r["feature"], r["mean_abs_shap"])

    plt.figure()
    shap.plots.beeswarm(values, max_display=12, show=False)
    plt.title("SHAP: drivers of next-hour traffic predictions")
    plt.tight_layout()
    plt.savefig(common.FIGURES_DIR / "shap_beeswarm.png", dpi=150)
    plt.close("all")
    logger.info("Saved SHAP figure: %s", common.FIGURES_DIR / "shap_beeswarm.png")
    return importance, metrics


def plot_predictions(dates, actual, predicted) -> None:
    week = slice(0, 24 * 7)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(dates[week], actual[week], label="Actual", linewidth=1.5)
    ax.plot(dates[week], predicted[week], label="LSTM prediction", linewidth=1.2, linestyle="--")
    ax.set(title="LSTM next-hour predictions: first week of the 2018 test data",
           ylabel="Vehicles per hour")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(common.FIGURES_DIR / "lstm_predictions.png", dpi=150)
    plt.close(fig)
    logger.info("Saved LSTM figure: %s", common.FIGURES_DIR / "lstm_predictions.png")


def main() -> int:
    common.configure_logging("03_deep_learning_shap")
    common.set_seeds()
    logger.info("Task 3 deep learning and explainability started")
    try:
        for folder in (common.MODELS_DIR, common.RESULTS_DIR, common.FIGURES_DIR, common.MLFLOW_DIR):
            folder.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(common.MLFLOW_URI)
        if mlflow.get_experiment_by_name("smart_city_traffic") is None:
            mlflow.create_experiment("smart_city_traffic", artifact_location=common.MLFLOW_ARTIFACTS)
        mlflow.set_experiment("smart_city_traffic")

        df = common.load_features()
        train_mask = df["date_time"].dt.year < common.TEST_YEAR
        df, t_mean, t_std = add_step_features(df, train_mask)
        X, y, target_dates = build_sequences(df)
        is_test = target_dates.year == common.TEST_YEAR
        X_train, y_train, X_test, y_test = X[~is_test], y[~is_test], X[is_test], y[is_test]
        logger.info("Sequences: %d train, %d test (2018)", len(X_train), len(X_test))

        model, history = train_lstm(X_train, y_train)
        predicted = model.predict(X_test, verbose=0).ravel() * t_std + t_mean
        actual = y_test * t_std + t_mean
        lstm = evaluate(actual, predicted)
        logger.info("LSTM on 2018: MAE %.1f, RMSE %.1f, R2 %.3f", *lstm.values())
        previous_hour = X_test[:, -1, 0] * t_std + t_mean      # last hour in each window
        naive = evaluate(actual, previous_hour)
        logger.info("Reference, 'same as previous hour': MAE %.1f, RMSE %.1f, R2 %.3f", *naive.values())

        model_path = common.MODELS_DIR / "lstm_traffic.keras"
        model.save(model_path)
        logger.info("Saved LSTM model: %s", model_path)

        plot_predictions(target_dates[is_test], actual, predicted)
        importance, surrogate = run_shap(df)

        pd.DataFrame([{"model": "lstm", **lstm}, {"model": "previous_hour_baseline", **naive},
                      {"model": "surrogate_gradient_boosting", **surrogate}]).round(4).to_csv(
            common.RESULTS_DIR / "deep_learning_metrics.csv", index=False)

        with mlflow.start_run(run_name="deep_learning_lstm"):
            mlflow.set_tags({"task": "deep_learning", "algorithm": "lstm",
                             "explainability": "SHAP on surrogate gradient boosting"})
            mlflow.log_params({"window_hours": WINDOW, "lstm_units": LSTM_UNITS, "batch_size": BATCH_SIZE,
                               "max_epochs": EPOCHS, "epochs_run": len(history.history["loss"]),
                               "step_features": ", ".join(STEP_FEATURES)})
            mlflow.log_metrics({**lstm, **{f"baseline_{k}": v for k, v in naive.items()},
                                **{f"surrogate_{k}": v for k, v in surrogate.items()}})
            mlflow.log_artifact(str(model_path), artifact_path="model")
            for name in ["lstm_predictions.png", "shap_beeswarm.png"]:
                mlflow.log_artifact(str(common.FIGURES_DIR / name))
            mlflow.log_artifact(str(common.RESULTS_DIR / "shap_feature_importance.csv"))
        logger.info("Logged deep learning results to MLflow")
    except Exception:
        logger.error("Task 3 failed", exc_info=True)
        return 1
    logger.info("Task 3 deep learning and explainability finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
