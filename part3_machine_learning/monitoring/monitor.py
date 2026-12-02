"""
monitor.py - Tasks 6.4 and 6.5: model monitoring and alerting.

Simulates monitoring the deployed champion model month by month through 2018.

Checks, per month:
  1. Prediction error drift - monthly MAE against the MAE recorded for the
     champion in MLflow. ALERT if it exceeds the baseline by more than 30%.
  2. Feature drift (demand) - Population Stability Index (PSI) of traffic volume
     against the same month in 2017. ALERT if PSI > 0.25.
  3. Feature drift (temperature) - PSI of temperature, same comparison. Reported
     as WATCH only: temperature varies a lot year to year and SHAP showed it has
     little influence on predictions, so it does not raise an alert on its own.

A simulated sensor fault (+25% traffic readings in September 2018) is also run
through the same checks, to show that the alert fires when it should.

Outputs: monitoring/monitoring_report.csv, monitoring/status.json,
         monitoring/monitoring_dashboard.png

Usage (from part3_machine_learning):
    python monitoring/monitor.py
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

logger = logging.getLogger(__name__)

OUT_DIR = Path(__file__).resolve().parent
MODEL_NAME, MODEL_ALIAS = "regression_gradient_boosting", "champion"
ERROR_TOLERANCE = 1.30         # ALERT if monthly MAE > baseline x 1.30
PSI_ALERT = 0.25               # widely used rule of thumb: > 0.25 = significant shift
REFERENCE_YEAR = 2017
SIMULATED_FAULT = 1.25         # sensor reads 25% high


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index over deciles of the reference distribution."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference) + 1e-4
    cur = np.histogram(current, edges)[0] / len(current) + 1e-4
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check_month(label, current, reference, model, baseline_mae) -> dict:
    mae = float(np.mean(np.abs(model.predict(current[common.FEATURES]) - current["traffic_volume"])))
    demand_psi = psi(reference["traffic_volume"], current["traffic_volume"])
    temp_psi = psi(reference["temp_c"], current["temp_c"])
    reasons = []
    if mae > baseline_mae * ERROR_TOLERANCE:
        reasons.append(f"error drift: MAE {mae:.0f} is {mae / baseline_mae:.2f}x the baseline {baseline_mae:.0f}")
    if demand_psi > PSI_ALERT:
        reasons.append(f"demand drift: traffic PSI {demand_psi:.2f} > {PSI_ALERT}")
    status = "ALERT / Requires investigation" if reasons else "PASS / Normal"
    row = {"period": label, "hours": len(current), "mae": round(mae, 1),
           "mae_ratio": round(mae / baseline_mae, 2), "traffic_psi": round(demand_psi, 3),
           "temperature_psi": round(temp_psi, 3),
           "temperature_note": "WATCH" if temp_psi > PSI_ALERT else "",
           "status": status, "reason": "; ".join(reasons)}
    if reasons:
        logger.warning("%s: %s (%s)", label, status, row["reason"])
    else:
        logger.info("%s: %s (MAE %.0f, traffic PSI %.3f)", label, status, mae, demand_psi)
    return row


def dashboard(report: pd.DataFrame, baseline_mae: float) -> None:
    colours = ["tab:red" if s.startswith("ALERT") else "tab:green" for s in report["status"]]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.bar(report["period"], report["mae"], color=colours)
    ax1.axhline(baseline_mae, color="grey", linestyle="--", label=f"Baseline MAE {baseline_mae:.0f}")
    ax1.axhline(baseline_mae * ERROR_TOLERANCE, color="red", linestyle=":",
                label=f"Alert threshold (+{ERROR_TOLERANCE - 1:.0%})")
    ax1.set(ylabel="Monthly MAE (vehicles)", title="Model monitoring: prediction error drift (red = ALERT)")
    ax1.legend(fontsize=8)
    ax2.bar(report["period"], report["traffic_psi"], color=colours)
    ax2.axhline(PSI_ALERT, color="red", linestyle=":", label=f"Alert threshold (PSI {PSI_ALERT})")
    ax2.set(ylabel="Traffic volume PSI", title="Feature drift: traffic volume vs same month of 2017")
    ax2.legend(fontsize=8)
    plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "monitoring_dashboard.png", dpi=150)
    plt.close(fig)
    logger.info("Saved monitoring dashboard: %s", OUT_DIR / "monitoring_dashboard.png")


def main() -> int:
    common.configure_logging("monitor")
    logger.info("Monitoring simulation started")
    try:
        mlflow.set_tracking_uri(common.MLFLOW_URI)
        client = MlflowClient()
        version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        baseline_mae = client.get_run(version.run_id).data.metrics["mae"]
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
        logger.info("Monitoring %s version %s; baseline MAE from MLflow %.1f",
                    MODEL_NAME, version.version, baseline_mae)

        df = common.load_features()
        rows = []
        for month in range(1, 10):
            current = df[(df["date_time"].dt.year == common.TEST_YEAR) & (df["month"] == month)]
            reference = df[(df["date_time"].dt.year == REFERENCE_YEAR) & (df["month"] == month)]
            rows.append(check_month(f"{common.TEST_YEAR}-{month:02d}", current, reference, model, baseline_mae))

        # Simulated incident: a miscalibrated sensor reads traffic 25% high in September 2018
        september = df[(df["date_time"].dt.year == common.TEST_YEAR) & (df["month"] == 9)].copy()
        september["traffic_volume"] = september["traffic_volume"] * SIMULATED_FAULT
        reference = df[(df["date_time"].dt.year == REFERENCE_YEAR) & (df["month"] == 9)]
        logger.info("Running simulated sensor fault: September 2018 traffic readings x %.2f", SIMULATED_FAULT)
        rows.append(check_month("2018-09 (simulated fault)", september, reference, model, baseline_mae))

        report = pd.DataFrame(rows)
        report.to_csv(OUT_DIR / "monitoring_report.csv", index=False)
        real = report[~report["period"].str.contains("simulated")]
        overall = "ALERT / Requires investigation" if real["status"].str.startswith("ALERT").any() else "PASS / Normal"
        status = {
            "model": f"{MODEL_NAME} v{version.version} ({MODEL_ALIAS})",
            "baseline_mae": round(baseline_mae, 1),
            "overall_status": overall,
            "months_checked": len(real),
            "months_in_alert": real.loc[real["status"].str.startswith("ALERT"), "period"].tolist(),
            "simulated_fault_detected": bool(report.iloc[-1]["status"].startswith("ALERT")),
            "rules": {"error_drift": f"monthly MAE > baseline x {ERROR_TOLERANCE}",
                      "demand_drift": f"traffic PSI > {PSI_ALERT} vs same month of {REFERENCE_YEAR}",
                      "temperature": f"PSI > {PSI_ALERT} reported as WATCH only"},
        }
        (OUT_DIR / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        log = logger.warning if overall.startswith("ALERT") else logger.info
        log("Overall system status: %s (months in alert: %s); simulated fault detected: %s",
            overall, ", ".join(status["months_in_alert"]) or "none", status["simulated_fault_detected"])
        dashboard(report, baseline_mae)
    except Exception:
        logger.error("Monitoring failed", exc_info=True)
        return 1
    logger.info("Monitoring simulation finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
