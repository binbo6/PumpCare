from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/uci_hydraulic"
ANALYSIS_DIR = ROOT / "output/analysis"
FIG_DIR = ANALYSIS_DIR / "figures"
CLASS_NAMES = {0: "No leakage", 1: "Weak leakage", 2: "Severe leakage"}
PALETTE = ["#3C78A8", "#F2A541", "#D9544D"]


def savefig(name: str) -> None:
    plt.savefig(FIG_DIR / name, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ANALYSIS_DIR / "hydraulic_cycle_features.csv")
    df["leakage_label"] = df["pump_leakage"].map(CLASS_NAMES)
    order = [CLASS_NAMES[i] for i in range(3)]
    sns.set_theme(style="whitegrid", context="notebook")

    # Figure 1: class distribution.
    counts = df["leakage_label"].value_counts().reindex(order)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    bars = ax.bar(counts.index, counts.values, color=PALETTE, width=0.62)
    ax.set_title("Pump Leakage Class Distribution", weight="bold", pad=12)
    ax.set_ylabel("Operating cycles")
    ax.set_xlabel("")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, value + 25,
                f"{value}\n({value/len(df):.1%})", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    savefig("01_class_distribution.png")

    # Figure 2: key feature distributions, stable cycles only to reduce warm-up confounding.
    stable = df[df["stable"] == 0].copy()
    key_features = [
        ("FS1_q95", "Flow FS1 - 95th percentile (L/min)"),
        ("SE_q95", "Efficiency factor SE - 95th percentile (%)"),
        ("EPS1_mean", "Motor power EPS1 - mean (W)"),
        ("PS3_rms", "Pressure PS3 - RMS (bar)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    for ax, (feature, title) in zip(axes.flat, key_features):
        sns.boxplot(
            data=stable, x="leakage_label", y=feature, order=order,
            hue="leakage_label", hue_order=order, palette=PALETTE,
            legend=False, showfliers=False, ax=ax,
        )
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelrotation=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Key Sensor Features by Leakage Severity (Stable Cycles)",
                 fontsize=15, weight="bold", y=1.01)
    fig.tight_layout()
    savefig("02_key_feature_distributions.png")

    # Choose representative stable cycles closest to each class centroid.
    exemplar_features = ["FS1_q95", "SE_q95", "EPS1_mean", "PS3_rms"]
    z = StandardScaler().fit_transform(stable[exemplar_features])
    zdf = pd.DataFrame(z, index=stable.index, columns=exemplar_features)
    exemplar_indices = {}
    for cls in range(3):
        idx = stable.index[stable["pump_leakage"] == cls]
        centroid = zdf.loc[idx].mean(axis=0)
        distance = ((zdf.loc[idx] - centroid) ** 2).sum(axis=1)
        exemplar_indices[cls] = int(distance.idxmin())

    raw = {
        sensor: np.loadtxt(DATA_DIR / f"{sensor}.txt", dtype=np.float32)
        for sensor in ["FS1", "EPS1", "PS3"]
    }
    sensor_titles = {
        "FS1": "Flow FS1 (L/min)",
        "EPS1": "Motor power EPS1 (W)",
        "PS3": "Pressure PS3 (bar)",
    }
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 8.2), sharex=False)
    for ax, sensor in zip(axes, ["FS1", "EPS1", "PS3"]):
        for cls, color in zip(range(3), PALETTE):
            series = raw[sensor][exemplar_indices[cls]]
            time = np.linspace(0, 60, len(series), endpoint=False)
            ax.plot(time, series, label=CLASS_NAMES[cls], color=color, linewidth=1.25, alpha=0.92)
        ax.set_title(sensor_titles[sensor], loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("Time within operating cycle (s)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncols=3, loc="upper right")
    fig.suptitle("Representative 60-second Sensor Cycles", fontsize=15, weight="bold", y=1.01)
    fig.tight_layout()
    savefig("03_representative_cycles.png")

    summary = {
        "samples": int(len(df)),
        "stable_samples": int(len(stable)),
        "class_counts": {str(k): int(v) for k, v in df["pump_leakage"].value_counts().sort_index().items()},
        "stable_class_counts": {str(k): int(v) for k, v in stable["pump_leakage"].value_counts().sort_index().items()},
        "representative_cycle_indices_zero_based": {str(k): v for k, v in exemplar_indices.items()},
        "key_feature_medians_stable": {
            str(cls): {feature: float(stable.loc[stable.pump_leakage == cls, feature].median())
                       for feature, _ in key_features}
            for cls in range(3)
        },
    }
    (ANALYSIS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"figures={FIG_DIR}")


if __name__ == "__main__":
    main()
