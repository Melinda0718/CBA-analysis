# scripts/ — RQ3 队内比较

> **2026-11-03 起主口径为贝叶斯分层。** 旧 OLS 流程存为
> `../CBA_RQ3_队内比较_OLS存档.ipynb`，`reference_snapshot/pipeline.py` 是它导出的旧代码，仅作历史材料。

## 当前主口径

| 文件 | 内容 |
|---|---|
| `../CBA_RQ3_队内比较.ipynb` | 贝叶斯主流程：数据审计 → A/B/S 设计 → Gibbs → 后验 → WAIC → 诊断（已执行） |
| `bayes_rq3.py` | 主模型（A only）：Gibbs、CLR、收缩、森林图 |
| `bayes_mix.py` | 位置块 mix 版 + WAIC + 主系数表（`20_bayes_coefficients.csv`） |
| `bayes_zones.py` | 位置块乘积版（已弃用，保留作对照） |
| `diagnostics_rq3.py` | PPC、ESS、半季稳定性、折外 |
| `compare_specs.py` | RE / FE / 正交化 / 宽先验四规格内部核查 |

## 旧版说明（历史）

| Notebook | 内容 |
|---|---|
| `../CBA_RQ3_队内比较_OLS存档.ipynb` | 802 条球队—场次 → 双方固定效应 + 闭合占比 → 块检验 → 位置机制（Ridge） → 阶梯 / 敏感性 / 图 |

notebook 是**唯一源文件**。改代码 → 改 notebook → 从头跑一遍 → 所有 CSV / 图 更新。

## 这个目录只有两个工具

| 文件 | 作用 |
|---|---|
| `nb_percent.py` | percent 格式（`# %%`）与 `.ipynb` 互转 |
| `export_snapshot.py` | 从 notebook 导出 `reference_snapshot/pipeline.py` 与 `plots_mpl.py` |

`reference_snapshot/*.py` 只是导出的参考副本，**改它不会生效**。要更新：

```powershell
C:\Users\gyz20\anaconda3\python.exe RQ3_队内比较\scripts\export_snapshot.py
```

## 运行环境

```bash
C:\Users\gyz20\anaconda3\python.exe    # Python 3.13.5 / statsmodels 0.14.6 / sklearn 1.6.1 / pandas 2.2.3
```

RQ3 用 **statsmodels** 做固定效应与聚类稳健标准误；sklearn 只做交叉验证与 Ridge。

## 数据流

```
CBA_RQ3_队内比较.ipynb
   ├─▶ 00_team_game_matrix.csv          802 行：闭合占比 + 30 个分侧交互 + S_own
   ├─▶ 01_design_audit.csv              闭合、交互定义、镜像 max|δ+η|、聚类单位
   ├─▶ 02_model_ladder.csv              m0–m4 与 m5r 的样本内 R²、CV R²、CV AUC
   ├─▶ 03_margin_coefficients.csv       1/9 组成对比与每 +1 SD 关联
   ├─▶ 05_block_tests.csv               块检验：占比（分差/胜负）、交互（样本内）
   ├─▶ 05b_mechanism_cv.csv             机制组外 R²：占比 / OLS / Ridge
   ├─▶ 06_within_team_variation.csv     组间/组内 SD 与 ICC
   ├─▶ 07_sensitivity.csv               剔除大分差 / 主客拆分 / CLR / 逐一剔除
   ├─▶ 07b_time_split.csv               前 60% → 后 40%
   ├─▶ 08_oof_predictions.csv           m0–m4 的折外概率
   ├─▶ 09_calibration.csv               胜负模型校准五等分
   ├─▶ 11_verdict.csv                   结论表
   ├─▶ 12_zone_within.csv               收缩后的位置效应（热图数据）
   ├─▶ 12_environment_lock.txt / 13_run_manifest.json
   └─▶ 图：within_team_variation / model_ladder / share_effects / zone_heatmap / calibration / overview
```

## 没有 pkl 缓存（故意的）

全流程约 20 秒（802 行、OLS + 少量 GLM + 5 折 Ridge 网格），还没有慢到需要缓存；
加缓存只会增加「键对不上」的维护成本。改图只跑 §11。

## 几个容易踩的坑

**1. 先闭合，再丢参照。**
10 类占比之和不为 1（还有 `Other`）。notebook 先把 10 类除以行和再乘 100，然后丢 `Putbacks`；
不闭合会让 `Other` 混进参照项。

**2. 闭合后不能全进回归。**
行和恒为 100pp，10 列 + 截距共线。丢 `Putbacks` 后块检验为 9 df；中心化对比用 1/9 权重。

**3. 双方身份与镜像结构。**
模型同时含 `C(team)` 与 `C(opp)`，因此 \(\hat\eta_j=-\hat\delta_j\)（notebook 里有 `max|δ+η|` 断言）。
**自己块与对手块不是两份独立证据**，只报一个块。

**4. 交互必须先正则再解释。**
30×2 个交互的 OLS 会严重过拟合（CV R² 为负）；机制主证据是 Ridge 的组外增量，
热图用收缩系数、只作描述性，不逐格解释显著性。

**5. 中文标签不要进图。**
figure 用 Arial，没有中文字形，会显示成方框。图里的模型名、战术名都走英文映射（`EN` / `SHORT`）。

## 与 RQ2b 的关系

- **RQ2b**：跨队、赛前口径，修正后未发现稳定正向 AUC 增量；
- **RQ3**：贝叶斯分层下的队内关联（完整模型：空切 +1.77、挡拆持球人 −1.09 分/队内 SD；后验 R² 0.604），位置块使 WAIC 降低 34.9。

`S_pre` 与 `RQ2_赛前预测/00_design_matrix_lag.csv` 逐场对齐（最大差 < 1e-12），两个文件夹不会出现口径漂移。

## 结论边界（写在 README 里，防止误传）

战术与本场分差**同时测量**，因此所有系数只能读作「关联」。没有节次 / 回合级时间戳，
就无法排除「比赛状态 → 战术」这条反向通道。任何「某战术能赢球」的因果表述都超出数据支持。
