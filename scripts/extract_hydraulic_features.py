from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/uci_hydraulic"
OUTPUT_DIR = ROOT / "output/analysis"
SENSORS = [
    # PS1 is intentionally excluded: the official archive contains only 2166
    # rows and its final row is truncated (499 rather than 6000 samples).
    "PS2", "PS3", "PS4", "PS5", "PS6",
    "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4",
    "VS1", "CE", "CP", "SE",
]


def extract_sensor_features(sensor: str) -> pd.DataFrame:
    values = np.loadtxt(DATA_DIR / f"{sensor}.txt", dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]

    n_points = values.shape[1]
    edge = max(1, n_points // 10)
    diffs = np.diff(values, axis=1) if n_points > 1 else np.zeros_like(values)

    features = {
        f"{sensor}_mean": np.mean(values, axis=1),
        f"{sensor}_std": np.std(values, axis=1),
        f"{sensor}_min": np.min(values, axis=1),
        f"{sensor}_max": np.max(values, axis=1),
        f"{sensor}_range": np.ptp(values, axis=1),
        f"{sensor}_rms": np.sqrt(np.mean(np.square(values), axis=1)),
        f"{sensor}_q05": np.quantile(values, 0.05, axis=1),
        f"{sensor}_q25": np.quantile(values, 0.25, axis=1),
        f"{sensor}_median": np.quantile(values, 0.50, axis=1),
        f"{sensor}_q75": np.quantile(values, 0.75, axis=1),
        f"{sensor}_q95": np.quantile(values, 0.95, axis=1),
        f"{sensor}_mean_abs_diff": np.mean(np.abs(diffs), axis=1),
        f"{sensor}_edge_delta": (
            np.mean(values[:, -edge:], axis=1) - np.mean(values[:, :edge], axis=1)
        ),
    }
    return pd.DataFrame(features)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    profile = pd.read_csv(
        DATA_DIR / "profile.txt",
        sep="\t",
        header=None,
        names=["cooler", "valve", "pump_leakage", "accumulator", "stable"],
    )

    feature_frames = []
    metadata = []
    for sensor in SENSORS:
        frame = extract_sensor_features(sensor)
        if len(frame) != len(profile):
            raise ValueError(f"{sensor}: {len(frame)} rows, expected {len(profile)}")
        feature_frames.append(frame)
        metadata.append({"sensor": sensor, "n_features": frame.shape[1]})
        print(f"{sensor}: {frame.shape[1]} features")

    features = pd.concat(feature_frames, axis=1)
    constant_columns = [c for c in features.columns if features[c].nunique(dropna=False) <= 1]
    features = features.drop(columns=constant_columns)
    dataset = pd.concat([profile, features], axis=1)

    dataset.to_csv(OUTPUT_DIR / "hydraulic_cycle_features.csv", index=False)
    pd.DataFrame(metadata).to_csv(OUTPUT_DIR / "feature_metadata.csv", index=False)
    (OUTPUT_DIR / "constant_features_removed.txt").write_text(
        "\n".join(constant_columns), encoding="utf-8"
    )

    print(f"samples={len(dataset)}")
    print(f"features_before_drop={sum(x.shape[1] for x in feature_frames)}")
    print(f"constant_removed={len(constant_columns)}")
    print(f"features_after_drop={features.shape[1]}")
    print(f"missing_values={int(features.isna().sum().sum())}")
    print(f"output={OUTPUT_DIR / 'hydraulic_cycle_features.csv'}")


if __name__ == "__main__":
    main()
