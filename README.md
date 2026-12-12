# PumpCare · 水泵设备智慧预测与健康管理

PumpCare 是面向水泵预测性维护的研究原型。它用一分钟内的流量、压力、电机功率、温度、振动和效率等信号，判断泵在**当前运行周期**处于无内泄漏、轻微内泄漏还是严重内泄漏状态。

项目源自利欧集团水泵健康管理赛题。当前开源版本提供离线特征提取、模型训练、交叉验证和误差分析。实验使用公开液压试验台数据，尚未在利欧现场设备上验证，也未实现故障提前量或剩余寿命预测。

## 实验发现

**验证方式会改变模型排名。** 随机划分时随机森林略优，按连续周期分组后逻辑回归表现更好。下表为五折 Macro-F1 的均值和标准差，三个泄漏等级权重相同。

| 模型 | 随机分层 | 连续周期分组 |
| --- | ---: | ---: |
| 逻辑回归 | 0.9917 ± 0.0039 | **0.9756 ± 0.0384** |
| 随机森林 | **0.9951 ± 0.0053** | 0.9643 ± 0.0481 |

[逐折指标](output/analysis/model_metrics_by_fold.csv) · [汇总表](output/analysis/model_metrics_summary.csv) · [随机森林逐周期预测](output/analysis/grouped_cv_predictions.csv)

![随机森林分组验证混淆矩阵，行表示真实等级，列表示预测等级](output/analysis/figures/05_grouped_confusion_matrix.png)

把五折的验证集预测合并后，随机森林共错分 50 个周期，其中 47 个发生在轻微和严重泄漏之间。480 个严重泄漏周期中，28 个被判为轻微，1 个被判为无泄漏。现场试点应单独跟踪严重泄漏被低估的频率。

## 从波形到分类

1. **筛选周期。** 原始数据含 2,205 个 60 秒周期。因本次使用的 PS1 文件不完整，保留其余 16 路信号。仅用 1,449 个稳定周期训练，其中无泄漏 489 个，轻微和严重各 480 个。
2. **提取特征。** 每路计算 13 项统计量，包括均值、均方根、分位数、相邻采样点平均绝对变化和首尾差值。剔除常量列后保留 203 个特征。稳定标记和各部件状态均不进入模型输入。
3. **分组验证。** 按原始周期序号每 25 个周期划为一组，筛选后共 66 组。同组样本始终进入同一折，减少相邻周期同时落入训练集与验证集的情况。该方法仍无法衡量跨设备泛化或未来时段的表现。
4. **分析信号。** 在全体稳定周期上拟合的随机森林中，效率因子 SE 与流量 FS1 合计占特征重要性的约 79.5%。该值反映模型如何分裂节点，不能据此确定故障原因。

![三种内泄漏等级的代表性流量、功率和压力波形](output/analysis/figures/03_representative_cycles.png)

## 快速复现

使用 Python 3.11。在仓库根目录执行以下命令即可利用[随仓库提供的特征表](output/analysis/hydraulic_cycle_features.csv)训练模型，无需下载波形。

```bash
git clone https://github.com/binbo6/PumpCare.git
cd PumpCare
python -m venv .venv
```

Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 执行 `source .venv/bin/activate`，然后运行

```bash
python -m pip install -r requirements.txt
python scripts/train_hydraulic_baseline.py
python scripts/build_analysis_sample.py
```

训练脚本会更新 `output/analysis/` 下的指标和图表，并生成 `pump_leakage_rf_baseline.joblib`。样本脚本会在 `output/supplement/` 生成每类 30 条的示例和字段说明。为复现分组结果，请保留特征表行序并使用依赖文件指定的 scikit-learn 1.8.0。

### 从原始波形开始（可选）

从 [UCI 数据集页面](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) 下载并解压数据，将 `profile.txt`、`FS1.txt` 等文件直接放入 `data/uci_hydraulic/`。以下操作会重新生成特征表、探索性分析图和训练结果。

```bash
python scripts/extract_hydraulic_features.py
python scripts/plot_hydraulic_eda.py
python scripts/train_hydraulic_baseline.py
```

## 后续计划

现场验证将优先检查传感器缺失、漂移和工况变化，再按设备和时间划分测试集，评估误报、漏报与预警提前量。计划将持续异常转为飞书工单，记录负责人、检查证据和维修结论。积累失效与维修历史后，再评估剩余寿命预测的可行性。

## 许可与数据署名

项目代码采用 [MIT 许可证](LICENSE)。

数据来源为 Nikolai Helwig、Eliseo Pignanelli、Andreas Schütze 的 *[Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21)*，UCI Machine Learning Repository，2015。原始数据及本仓库提供的衍生数据和图表遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目对原始信号进行了通道筛选、周期统计、样本筛选和可视化。
