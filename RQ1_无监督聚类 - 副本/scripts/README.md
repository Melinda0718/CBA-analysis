# scripts/

## 唯一需要编辑的文件

**`../CBA_RQ1_无监督聚类.ipynb`** —— notebook 是**唯一源文件**，里面包含数据清洗、CLR、三种聚类、
稳定性、ROC、配对检验、PCA、全部绘图代码与结论。

改代码 → 改 notebook → 从头跑一遍 → 图和结果全都更新。**不会再有任何东西覆盖你的修改。**

## 这个目录只剩一个工具

| 文件 | 作用 | 需要改吗 |
|---|---|---|
| `rebuild_tables.py` | 数据源更新时重建 `数据清洗\表1 / 表2` | 只在换数据时改顶部 `SRC` 路径 |

### 数据源更新时怎么用

```powershell
# 1) 改 rebuild_tables.py 顶部的 SRC 为新文件路径
# 2) 先试运行，看匹配报告与「未能确认」的比赛列表
C:\Python314\python.exe scripts\rebuild_tables.py
# 3) 确认无误后落盘
C:\Python314\python.exe scripts\rebuild_tables.py --write
```

它会打印「精确匹配 / 同日期 / 同对手」各多少侧、哪些比赛未能确认，并断言
`Other = 1 − ΣFREQ%`、`INT = FREQ% × 区域%`、无空值、198 列顺序不变。

## 图怎么出

绘图**直接写在 notebook 里**（matplotlib）：图 1 雷达、图 2 PCA 散点、图 3 ROC、图 4 质量—k 曲线，
每张同时保存 `600 dpi PNG` 与矢量 `PDF`，并内嵌在 notebook 输出里。

```text
notebook §6/§7/§8/§11  ──▶  fig1_tactic_radar.png/.pdf
                        ──▶  fig2_pca_scatter.png/.pdf
                        ──▶  fig3_roc.png/.pdf
                        ──▶  fig4_quality_k.png/.pdf
```

要求用 **Anaconda 的 Python**（`C:\Users\gyz20\anaconda3\python.exe`）跑 notebook：`C:\Python314`
没有 matplotlib。旧版的 GDI+ 渲染链（`_figures.json` + `draw.ps1` + `pdf.py`）已废弃并删除。

## `reference_snapshot/`

早期从 notebook 拆出来的脚本副本（`pipeline.py` / `roc.py` / `significance.py` / `embed.py` /
`plot.py` / `robustness.py`），**仅供对照阅读，不随主口径更新**。改这里**不会生效**——正式代码在
notebook 里，其中 `plot.py` 对应的是已废弃的几何绘图链。

## 常见问题

**`ModuleNotFoundError: matplotlib`**
你用的不是 Anaconda 的 Python。用
`C:\Users\gyz20\anaconda3\python.exe -m jupyter notebook` 启动。

**`FileNotFoundError: 数据清洗\表1_比赛级_普通.csv`**
notebook 默认从 `C:\Users\gyz20\Desktop\CBA` 出发；换机器时设环境变量 `CBA_BASE`。

**图没变？**
图在 §6 / §7 / §8 / §11 的绘图单元里，必须执行到那些单元（不是只跑到 §5）。
