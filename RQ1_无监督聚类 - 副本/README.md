# RQ1 无监督聚类（打法结构）

> **RQ1 = 描述性背景**：用 10 类战术占比刻画球队打法，回答“样本里有哪些典型打法结构”。
> 它不参与 RQ2 / RQ3 的变量筛选、模型拟合或显著性判断，也不构成主分析的证据。
> 编号对照见 `../方案/RQ编号对照_20261101.md`。

## 入口

- 主 notebook：`CBA_RQ1_无监督聚类.ipynb`（**唯一源文件**：数据 → CLR → 三种聚类 → 稳定性
  → 图 1–4 → 配对检验 → 结论，全部齐全，从头跑一遍即可复现）
- 方法说明：`methods_K-means_PAM_Ward_PCA_CLR.md`
- 脚本说明：`scripts/README.md`

## 流程

1. 读取 `数据清洗/表1_比赛级_普通.csv` 的 10 类战术占比（802 条球队—场次）；
2. CLR 变换；
3. 比较 Ward.D2、PAM、K-means（\(k=2,\ldots,6\)）；
4. 按 `game_id` 分组评估聚类稳定性（ARI / AMI）；
5. 在 notebook 内直接用 matplotlib 画图（600 dpi PNG + 矢量 PDF），并给出结论。

当前主结果为 **Ward.D2、k=3**，中位 ARI = 0.984；三类样本量 656 / 72 / 74。
该结果只说明分组可重复，不说明簇与胜负存在关系。

## 主要产物

| 文件 | 内容 |
|---|---|
| `02_cluster_indices.csv` | 聚类内部指标（WSS / 轮廓 / CH / DB） |
| `03_stability_ari_ami.csv` | 按比赛分组 10 折 × 10 次的中位 ARI / AMI |
| `04_cluster_winrate_metrics.csv` | 以簇内胜率为评分的分类指标 |
| `05_winrate_by_cluster_*.csv` | 三种算法 k=3 的分簇胜率 |
| `06_cluster_labels.csv` | 每场主客的簇标签（应用示例面板的球队画像来源） |
| `08_roc_k3.csv` | ROC 折线点（图 3 的数据） |
| `09_*` / `10_*` / `11_*` | 簇间对位与分差档描述 |
| `fig1_tactic_radar.*` | 图 1 三类画像雷达（PNG 600 dpi + PDF） |
| `fig2_pca_scatter.*` | 图 2 CLR 空间的 PCA 投影 |
| `fig3_roc.*` | 图 3 胜率评分 ROC |
| `fig4_quality_k.*` | 图 4 簇质量与稳定性随 k 的变化 |

逐场的原始占比与 CLR 坐标不再落盘（`00_*` / `01_*` / `07_*` 已移除），
它们是中间数据，notebook 每次运行都会重算。

## 运行环境

绘图单元需要 matplotlib，请用 Anaconda 的 Python 启动 Jupyter：

```powershell
C:\Users\gyz20\anaconda3\python.exe -m jupyter notebook
```

`C:\Python314` 没有 matplotlib（其余单元仍能跑，但图 1–4 会报 `ModuleNotFoundError`）。

## 边界

- 聚类稳定 ≠ 与胜负有关；
- 全季、同场簇标签不进入 RQ2；
- RQ3 使用连续占比，不把簇标签作为常规控制变量；
- 不同簇中的 RQ3 关联只能作为另行设计的探索性异质性分析。
