from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "output" / "analysis"
FIGURES = ANALYSIS / "figures"
RANDOM_STATE = 42


def score_model(name, model, X, y, cv, groups=None, validation=""):
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
    }
    result = cross_validate(
        model, X, y, cv=cv, groups=groups, scoring=scoring, n_jobs=-1
    )
    rows = []
    for fold in range(len(result["test_accuracy"])):
        rows.append(
            {
                "model": name,
                "validation": validation,
                "fold": fold + 1,
                "accuracy": result["test_accuracy"][fold],
                "balanced_accuracy": result["test_balanced_accuracy"][fold],
                "macro_f1": result["test_macro_f1"][fold],
            }
        )
    return rows


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ANALYSIS / "hydraulic_cycle_features.csv")
    stable = df.loc[df["stable"] == 0].copy()

    admin = ["cooler", "valve", "pump_leakage", "accumulator", "stable"]
    feature_cols = [c for c in stable.columns if c not in admin]
    X = stable[feature_cols]
    y = stable["pump_leakage"].astype(int)

    # Contiguous blocks preserve temporal neighbourhoods and prevent adjacent
    # cycles from being split freely across train and validation folds.
    groups = (stable.index.to_numpy() // 25).astype(int)
    random_cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    grouped_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )

    models = {
        "Logistic regression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        C=0.5,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    rows = []
    for name, model in models.items():
        rows.extend(
            score_model(name, model, X, y, random_cv, validation="Random stratified CV")
        )
        rows.extend(
            score_model(
                name,
                model,
                X,
                y,
                grouped_cv,
                groups=groups,
                validation="Grouped contiguous-block CV",
            )
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(ANALYSIS / "model_metrics_by_fold.csv", index=False)

    summary = (
        metrics.groupby(["model", "validation"])[
            ["accuracy", "balanced_accuracy", "macro_f1"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(v) for v in col if v).rstrip("_") for col in summary.columns
    ]
    summary.to_csv(ANALYSIS / "model_metrics_summary.csv", index=False)

    rf = models["Random forest"]
    pred = cross_val_predict(
        rf, X, y, cv=grouped_cv, groups=groups, n_jobs=-1, method="predict"
    )
    predictions = pd.DataFrame(
        {
            "cycle_index": stable.index,
            "group": groups,
            "actual": y.to_numpy(),
            "predicted": pred,
        }
    )
    predictions.to_csv(ANALYSIS / "grouped_cv_predictions.csv", index=False)

    grouped_metrics = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        "n_samples": int(len(y)),
        "n_features": int(len(feature_cols)),
        "n_groups": int(len(np.unique(groups))),
        "group_block_size_cycles": 25,
    }
    (ANALYSIS / "grouped_rf_metrics.json").write_text(
        json.dumps(grouped_metrics, indent=2), encoding="utf-8"
    )

    fitted = clone(rf).fit(X, y)
    joblib.dump(
        {"model": fitted, "feature_columns": feature_cols, "labels": [0, 1, 2]},
        ANALYSIS / "pump_leakage_rf_baseline.joblib",
    )

    feature_importance = pd.DataFrame(
        {"feature": feature_cols, "importance": fitted.feature_importances_}
    ).sort_values("importance", ascending=False)
    feature_importance["sensor"] = feature_importance["feature"].str.split("_").str[0]
    feature_importance.to_csv(ANALYSIS / "feature_importance.csv", index=False)
    sensor_importance = (
        feature_importance.groupby("sensor", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    sensor_importance.to_csv(ANALYSIS / "sensor_importance.csv", index=False)

    sns.set_theme(style="whitegrid", context="talk")
    plot_summary = (
        metrics.groupby(["model", "validation"], as_index=False)["macro_f1"].mean()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=plot_summary,
        x="validation",
        y="macro_f1",
        hue="model",
        palette=["#3B82F6", "#F59E0B"],
        ax=ax,
    )
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Pump leakage baseline: validation comparison")
    ax.legend(title="")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_model_comparison.png", dpi=180)
    plt.close(fig)

    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No leakage", "Weak", "Severe"],
        yticklabels=["No leakage", "Weak", "Severe"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Random forest: grouped CV confusion matrix")
    fig.tight_layout()
    fig.savefig(FIGURES / "05_grouped_confusion_matrix.png", dpi=180)
    plt.close(fig)

    top_sensors = sensor_importance.head(10).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_sensors["sensor"], top_sensors["importance"], color="#0F766E")
    ax.set_xlabel("Aggregated feature importance")
    ax.set_ylabel("Sensor")
    ax.set_title("Top sensor groups in the baseline model")
    fig.tight_layout()
    fig.savefig(FIGURES / "06_sensor_importance.png", dpi=180)
    plt.close(fig)

    condition_tables = {}
    for condition in ["cooler", "valve", "accumulator"]:
        table = pd.crosstab(stable["pump_leakage"], stable[condition])
        condition_tables[condition] = {
            str(row): {str(col): int(value) for col, value in values.items()}
            for row, values in table.to_dict(orient="index").items()
        }
    (ANALYSIS / "experimental_condition_crosstabs.json").write_text(
        json.dumps(condition_tables, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(summary.to_string(index=False))
    print(json.dumps(grouped_metrics, indent=2))
    print(sensor_importance.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
