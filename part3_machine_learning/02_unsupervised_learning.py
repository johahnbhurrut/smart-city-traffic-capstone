"""
02_unsupervised_learning.py - Task 2: unsupervised machine learning.

1. K-means clustering of traffic conditions (hour, weather severity, traffic volume),
   with k chosen from the elbow and silhouette scores, and each cluster named.
2. Association rule mining (Apriori) on time of day, day type and weather,
   keeping rules that predict the congestion level, ranked by lift.

Usage:
    python 02_unsupervised_learning.py
"""

import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import common

logger = logging.getLogger(__name__)

# Weather grouped into an ordered severity level for clustering and rules
WEATHER_GROUP = {
    "Clear": "Fair", "Clouds": "Fair",
    "Mist": "Low visibility", "Haze": "Low visibility", "Smoke": "Low visibility", "Fog": "Low visibility",
    "Drizzle": "Rain", "Rain": "Rain",
    "Snow": "Severe", "Squall": "Severe", "Thunderstorm": "Severe",
}
WEATHER_LEVEL = {"Fair": 0, "Low visibility": 1, "Rain": 2, "Severe": 3}

K_RANGE = range(2, 9)
CHOSEN_K = 6            # silhouette peaks at 6-7 and the elbow flattens after 6; 6 gives named, distinct clusters
SILHOUETTE_SAMPLE = 8000
MIN_SUPPORT = 0.005     # itemsets in at least 0.5% of hours (about 200 hours)
MIN_CONFIDENCE = 0.3
TOP_RULES = 10


# ---------------------------------------------------------------- k-means
def cluster_matrix(df: pd.DataFrame) -> np.ndarray:
    df = df.copy()
    df["weather_level"] = df["weather_main"].map(WEATHER_GROUP).map(WEATHER_LEVEL)
    cols = ["hour_sin", "hour_cos", "weather_level", "traffic_volume"]
    logger.info("Clustering on %s (standardised)", cols)
    return StandardScaler().fit_transform(df[cols]), df["weather_level"]


def choose_k(X: np.ndarray) -> pd.DataFrame:
    rng = np.random.RandomState(common.SEED)
    sample = rng.choice(len(X), SILHOUETTE_SAMPLE, replace=False)
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=common.SEED).fit(X)
        sil = silhouette_score(X[sample], km.labels_[sample])
        logger.debug("k=%d: inertia %.0f, silhouette %.3f", k, km.inertia_, sil)
        rows.append({"k": k, "inertia": round(km.inertia_), "silhouette": round(sil, 3)})
    table = pd.DataFrame(rows)
    best = table.loc[table["silhouette"].idxmax()]
    logger.info("Highest silhouette %.3f at k=%d; chosen k=%d (silhouette %.3f)",
                best["silhouette"], best["k"], CHOSEN_K,
                table.loc[table["k"] == CHOSEN_K, "silhouette"].iloc[0])
    return table


def name_cluster(row) -> str:
    if row["share_rain_or_severe"] > 0.5:
        return "Wet or severe weather, daytime" if row["avg_volume"] > 3000 else "Wet or severe weather, night and off-peak"
    hour = row["median_hour"]
    if hour < 6:
        return "Night, fair weather"
    if hour < 13:
        return "Morning and midday, fair weather"
    if hour < 19:
        return "Afternoon peak, fair weather"
    return "Evening, fair weather"


def run_kmeans(df: pd.DataFrame) -> pd.DataFrame:
    X, weather_level = cluster_matrix(df)
    selection = choose_k(X)
    selection.to_csv(common.RESULTS_DIR / "kmeans_k_selection.csv", index=False)

    km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=common.SEED).fit(X)
    df = df.assign(cluster=km.labels_, weather_level=weather_level)
    prof = df.groupby("cluster").agg(
        hours=("hour", "size"),
        median_hour=("hour", "median"),
        hour_range_10_90=("hour", lambda s: f"{s.quantile(0.1):.0f}-{s.quantile(0.9):.0f}"),
        avg_volume=("traffic_volume", "mean"),
        share_weekend=("is_weekend", "mean"),
        share_rain_or_severe=("weather_level", lambda s: (s >= 2).mean()),
    ).reset_index()
    prof["name"] = prof.apply(name_cluster, axis=1)
    prof = prof.sort_values("avg_volume", ascending=False).round(3)
    prof.to_csv(common.RESULTS_DIR / "kmeans_cluster_profiles.csv", index=False)
    for _, r in prof.iterrows():
        logger.info("Cluster %d '%s': %d hours, hours %s, average %.0f vehicles, %.0f%% rain or severe",
                    r["cluster"], r["name"], r["hours"], r["hour_range_10_90"], r["avg_volume"],
                    100 * r["share_rain_or_severe"])
    plot_kmeans(selection, df, prof)
    return selection, prof


def plot_kmeans(selection, df, prof) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(selection["k"], selection["inertia"], marker="o", color="tab:blue")
    ax1.set(xlabel="Number of clusters (k)", ylabel="Inertia (within-cluster spread)",
            title=f"Choosing k: elbow and silhouette (chosen k = {CHOSEN_K})")
    ax2 = ax1.twinx()
    ax2.plot(selection["k"], selection["silhouette"], marker="s", color="tab:orange")
    ax2.set_ylabel("Silhouette score", color="tab:orange")
    ax1.axvline(CHOSEN_K, color="grey", linestyle="--")
    fig.tight_layout()
    fig.savefig(common.FIGURES_DIR / "kmeans_k_selection.png", dpi=150)
    plt.close(fig)

    names = prof.set_index("cluster")["name"]
    sample = df.sample(6000, random_state=common.SEED)
    order = sorted(names.index, key=lambda c: names[c].startswith("Wet"))   # draw wet-weather clusters on top
    colours = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(10, 6))
    rng = np.random.RandomState(common.SEED)
    for i, cluster in enumerate(order):
        part = sample[sample["cluster"] == cluster]
        wet = names[cluster].startswith("Wet")
        ax.scatter(part["hour"] + rng.uniform(-0.3, 0.3, len(part)), part["traffic_volume"],
                   s=10 if wet else 4, marker="x" if wet else "o", alpha=0.7 if wet else 0.4,
                   color=colours[i], label=names[cluster])
    ax.set(xlabel="Hour of day", ylabel="Vehicles per hour", xticks=range(0, 24),
           title=f"Traffic conditions: {CHOSEN_K} k-means clusters (sample of 6,000 hours; x = rain or severe weather)")
    ax.legend(markerscale=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    fig.savefig(common.FIGURES_DIR / "kmeans_clusters.png", dpi=150)
    plt.close(fig)
    logger.info("Saved k-means figures to %s", common.FIGURES_DIR)


# ---------------------------------------------------------------- association rules
def transactions(df: pd.DataFrame) -> pd.DataFrame:
    time_of_day = pd.cut(df["hour"], [-1, 5, 9, 14, 18, 23],
                         labels=["Night (0-5)", "Morning peak (6-9)", "Midday (10-14)",
                                 "Afternoon peak (15-18)", "Evening (19-23)"]).astype(str)
    day_type = np.where(df["is_holiday"] == 1, "Holiday", np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))
    items = pd.DataFrame({
        "time": "time=" + time_of_day,
        "day": "day=" + pd.Series(day_type, index=df.index),
        "weather": "weather=" + df["weather_main"].map(WEATHER_GROUP),
        "congestion": "congestion=" + df["congestion_category"],
    })
    basket = pd.get_dummies(items, prefix="", prefix_sep="").astype(bool)
    logger.info("Built %d transactions with %d items", basket.shape[0], basket.shape[1])
    return basket


def plain_language(antecedent: str, consequent: str, confidence: float, lift: float) -> str:
    labels = {"day": "the day is a {}", "time": "the time is {}", "weather": "the weather is {}"}
    parts = []
    for item in antecedent.split(" & "):
        key, value = item.split("=", 1)
        parts.append(labels[key].format(value.lower()))
    conditions = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    level = consequent.split("=", 1)[1]
    return (f"When {conditions}, congestion is {level} in {confidence:.0%} of those hours, "
            f"{lift:.1f} times more likely than across all hours.")


def run_rules(df: pd.DataFrame) -> pd.DataFrame:
    basket = transactions(df)
    itemsets = apriori(basket, min_support=MIN_SUPPORT, use_colnames=True)
    rules = association_rules(itemsets, metric="confidence", min_threshold=MIN_CONFIDENCE)
    logger.info("Apriori found %d frequent itemsets and %d rules (support >= %.3f, confidence >= %.1f)",
                len(itemsets), len(rules), MIN_SUPPORT, MIN_CONFIDENCE)
    predicts_congestion = rules["consequents"].apply(
        lambda s: len(s) == 1 and next(iter(s)).startswith("congestion="))
    clean_antecedent = rules["antecedents"].apply(lambda s: not any(i.startswith("congestion=") for i in s))
    rules = rules[predicts_congestion & clean_antecedent].copy()
    logger.info("Kept %d rules that predict a congestion level", len(rules))

    rules["antecedent"] = rules["antecedents"].apply(lambda s: " & ".join(sorted(s)))
    rules["consequent"] = rules["consequents"].apply(lambda s: next(iter(s)))
    top = (rules.sort_values(["lift", "confidence"], ascending=False)
                .head(TOP_RULES)[["antecedent", "consequent", "support", "confidence", "lift"]]
                .round(3).reset_index(drop=True))
    top["meaning"] = top.apply(lambda r: plain_language(r["antecedent"], r["consequent"],
                                                        r["confidence"], r["lift"]), axis=1)
    top.to_csv(common.RESULTS_DIR / "association_rules_top.csv", index=False)
    for i, r in top.head(5).iterrows():
        logger.info("Rule %d (lift %.2f): %s", i + 1, r["lift"], r["meaning"])
    return top, len(rules)


def main() -> int:
    common.configure_logging("02_unsupervised_learning")
    common.set_seeds()
    logger.info("Task 2 unsupervised learning started")
    try:
        for folder in (common.RESULTS_DIR, common.FIGURES_DIR, common.MLFLOW_DIR):
            folder.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(common.MLFLOW_URI)
        if mlflow.get_experiment_by_name("smart_city_traffic") is None:
            mlflow.create_experiment("smart_city_traffic", artifact_location=common.MLFLOW_ARTIFACTS)
        mlflow.set_experiment("smart_city_traffic")

        df = common.load_features()
        selection, profiles = run_kmeans(df)
        top_rules, n_rules = run_rules(df)

        with mlflow.start_run(run_name="unsupervised_kmeans_and_rules"):
            mlflow.set_tags({"task": "unsupervised"})
            mlflow.log_params({"k": CHOSEN_K, "min_support": MIN_SUPPORT, "min_confidence": MIN_CONFIDENCE})
            mlflow.log_metrics({
                "silhouette_chosen_k": float(selection.loc[selection["k"] == CHOSEN_K, "silhouette"].iloc[0]),
                "congestion_rules_found": n_rules,
                "top_rule_lift": float(top_rules["lift"].iloc[0]),
            })
            for name in ["kmeans_k_selection.csv", "kmeans_cluster_profiles.csv", "association_rules_top.csv"]:
                mlflow.log_artifact(str(common.RESULTS_DIR / name))
            for name in ["kmeans_k_selection.png", "kmeans_clusters.png"]:
                mlflow.log_artifact(str(common.FIGURES_DIR / name))
        logger.info("Logged unsupervised results to MLflow")
    except Exception:
        logger.error("Task 2 failed", exc_info=True)
        return 1
    logger.info("Task 2 unsupervised learning finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
