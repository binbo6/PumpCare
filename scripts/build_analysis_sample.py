from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "output" / "analysis"
SAMPLE = ROOT / "output" / "supplement"
SAMPLE.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ANALYSIS / "hydraulic_cycle_features.csv")
stable = df[df["stable"] == 0].copy()
selected = [
    "pump_leakage",
    "FS1_q95",
    "SE_q95",
    "EPS1_mean",
    "PS3_rms",
    "VS1_rms",
    "TS2_mean",
]

sample = (
    stable.groupby("pump_leakage", group_keys=False)
    .apply(lambda x: x.sample(n=30, random_state=42), include_groups=False)
    .reset_index(names="source_cycle_index")
)
sample = sample[["source_cycle_index"] + [c for c in selected if c != "pump_leakage"]]
labels = stable.loc[sample["source_cycle_index"], "pump_leakage"].to_numpy()
sample.insert(1, "pump_leakage", labels)
sample.to_csv(SAMPLE / "水泵内泄漏_90条脱敏分析样本.csv", index=False)

dictionary = pd.DataFrame(
    [
        ["source_cycle_index", "公开数据中的运行周期编号", "-", "仅用于复核"],
        ["pump_leakage", "内泄漏等级：0无、1轻微、2严重", "类别", "预测目标"],
        ["FS1_q95", "流量传感器FS1周期内95%分位数", "L/min", "流量水平"],
        ["SE_q95", "效率因子SE周期内95%分位数", "%", "综合效率"],
        ["EPS1_mean", "电机功率EPS1周期均值", "W", "能耗负载"],
        ["PS3_rms", "压力PS3周期均方根", "bar", "局部压力"],
        ["VS1_rms", "振动VS1周期均方根", "mm/s", "振动强度"],
        ["TS2_mean", "温度TS2周期均值", "°C", "热状态"],
    ],
    columns=["字段", "含义", "单位", "用途"],
)
dictionary.to_csv(SAMPLE / "分析样本字段说明.csv", index=False)

