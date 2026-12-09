# scripts/ — RQ2b 赛前预测主线

> **2026-10-27 修正版**：滞后特征已改为球队自身历史值，并向过去联盟均值收缩。
> 本文件夹只承担「跨队 + 赛前」边界检验；RQ3 是同场占比的队内三角验证，二者不互相替代。
> 修正后 `S+B_lag − S = −0.030`（95% 配对区间 [−0.071, +0.009]），未发现稳定正向增量。

## 唯一需要编辑的文件

| Notebook | 内容 |
|---|---|
| **`../CBA_RQ2_赛前预测主线.ipynb`** | **全部分析**：设计矩阵 → 严格滞后特征 → 泄漏审计 → 时间折 → 主结果（5 集 × 3 学习器）→ 事前判据 → 敏感性 → 校准 → 图 |

notebook 是**唯一源文件**。改代码 → 改 notebook → 从头跑一遍 → 所有 CSV / 图 全部更新。

## 这个目录只有两个工具

| 文件 | 作用 | 需要改吗 |
|---|---|---|
| `nb_percent.py` | percent 格式（`# %%`）与 `.ipynb` 互转 | 不用 |
| `export_snapshot.py` | 从 notebook 导出 `reference_snapshot/pipeline.py` 与 `plots_mpl.py` | 不用 |
| `diagnose_collinearity.py` | 共线审计：R²、VIF、块检验不变性、主成分阶梯 → `20_collinearity_audit.csv` | 换数据时才看 |

`export_snapshot.py` 的用途只有一个：让 `.py` 副本与 notebook 保持一致，方便用 git diff / 文本工具审阅。
**改 `reference_snapshot/*.py` 不会生效**——改 notebook，然后重新导出：

```powershell
C:\Users\gyz20\anaconda3\python.exe RQ2_赛前预测\scripts\export_snapshot.py
```

## 运行环境：Anaconda（不是 C:\Python314）

```bash
C:\Users\gyz20\anaconda3\python.exe      # Python 3.13.5 / sklearn 1.6.1 / xgboost 3.1.1 / matplotlib 3.10.0
```

⚠️ `C:\Python314` 里没有 matplotlib 和 jupyter。notebook 的 kernel 指向 Anaconda，脚本也用它跑。

## 数据流

```
CBA_RQ2_赛前预测主线.ipynb
   ├─▶ 00_design_matrix_lag.csv        401 行；只有赛前可得列（无同场战术列）
   ├─▶ 01_lag_audit.csv                泄漏审计：暴力重算、日期边界、反例口径
   ├─▶ 02_time_folds.csv               5 个时间折的训练/测试日期
   ├─▶ 03_prospective_auc.csv          主结果：特征集 × 学习器
   ├─▶ 04_time_fold_auc.csv            逐折长表（画折线用）
   ├─▶ 05_learner_time_fold_wins.csv   树模型 vs L2 的逐折胜负
   ├─▶ 06_paired_bootstrap_ci.csv      增量 + 配对 CI
   ├─▶ 07_hyperparameters.csv          每折选中的超参
   ├─▶ 08_time_oof_predictions.csv     时间 OOF 概率（ROC / 校准）
   ├─▶ 09_rq2a_anchor.csv              从 监督基线/01_baseline_auc.csv 复制的对照读数
   ├─▶ 10_sensitivity_history.csv      收缩强度 k / 历史窗口
   ├─▶ 11_sensitivity_time_design.csv  burn-in 比例 / 时间折数
   ├─▶ 11b_fixed_penalty.csv           固定正则强度（排除调参假象）
   ├─▶ 12_fold_boundary_comparison.csv 按日期块 vs 按行号切折
   ├─▶ 13_calibration.csv              校准五等分
   ├─▶ 14_verdict.csv                  事前判据逐条判定
   ├─▶ 18_dilution_diagnostic.csv      "加特征为什么反而降"的诊断（安慰剂 / 稀释 / 子组）
   ├─▶ 19_incremental_information.csv  共享方差 / 正交化 / AUC-Brier-log-loss 三指标
   ├─▶ 20_collinearity_audit.csv       共线审计（R² / VIF / 块检验不变性 / 主成分阶梯）
   ├─▶ 15_cv_results_cache.pkl         CV 结果缓存
   ├─▶ 16_environment_lock.txt / 17_run_manifest.json
   └─▶ 图：time_cv_design / prospective_auc / increment_forest /
           fold_trajectory / calibration / overview（svg+pdf）
```

`09_rq2a_anchor.csv` 依赖同级的 `监督基线/01_baseline_auc.csv`。若换机器、该文件不在，notebook 会跳过这一步并打印提示，其余输出不受影响。

## pkl 缓存：别白跑

全量模型约 **2.5 分钟**（L2 很快，随机森林占大头）。所有 CV 结果缓存在 `15_cv_results_cache.pkl`。

**缓存键 = 设计矩阵内容 + 特征集定义 + 三个网格 + CV 结构 + 核心函数源码 + 运行环境版本。**
任一项变了 → 键不匹配 → 自动重跑，绝不返回过期结果。

| 你改了什么 | 会不会重跑模型 |
|---|---|
| 图（§9） | 不会——图只读 CSV |
| 表格排版 / 判据文字 | 不会 |
| 超参网格、折数、`prior_k` | 会（缓存键包含这些） |
| 换数据 / 换 sklearn 版本 | 会 |

先确认：

```powershell
C:\Users\gyz20\anaconda3\python.exe RQ2_赛前预测\scripts\reference_snapshot\pipeline.py --check
```

## 两个容易踩的坑

**1. 命中缓存仍要一两分钟。**
配对 bootstrap（5 个对比 × 2000 次重抽样）每次运行都会重算，它不在缓存里。**只想看图**就直接跑 §9 那个单元，不碰 §4。

**2. 中文乱码。**
在 PowerShell 里跑脚本前设 `$env:PYTHONIOENCODING='utf-8'`；notebook 内部已处理。

## 与 `监督基线` 的关系

- `监督基线/CBA_监督基线_修订版_RQ1边界版.ipynb` 的 §6 是 RQ2b 的**早期简版**（5 个时间折、按行号切折、无审计）；
- 本文件夹是 RQ2b 的**完整主线**：日期块切折、独立泄漏审计、4 组敏感性、固定正则对照、校准；
- 两边的 RQ2a 读数（`S` 0.775 / `S+B` 0.816）只作对照，**不能与 RQ2b 的时间折 AUC 直接比较**（评估窗不同），详见 `methods_滚动起点CV与滞后特征.md` §四。

## 常见问题

**`ModuleNotFoundError: xgboost`** —— 你用的不是 Anaconda 的 python。

**`FileNotFoundError: 数据清洗\表1_比赛级_普通.csv`** —— 脚本默认从 `C:\Users\gyz20\Desktop\CBA` 出发；换机器时设 `CBA_BASE` 环境变量。

**图里字体不是 Arial** —— 非 Windows 机器没有 Arial，把 `plt.rcParams["font.family"]` 换成 `DejaVu Sans` 即可，不影响结果。
