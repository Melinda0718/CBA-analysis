# -*- coding: utf-8 -*-
# %% [markdown]
# # RQ2b 赛前预测主线：严格赛前滞后特征 × rolling-origin 时间 CV
#
# > 本 notebook 是这一条主线的**唯一源文件**。改代码 → 改 notebook → 从头跑一遍 → 全部 CSV / 图更新。
#
# | 节 | 内容 |
# |---|---|
# | §1 | 设计矩阵（401 行，每场一行，主队视角；只含赛前可得列） |
# | §1.2 | 严格赛前特征：`S_pre`（收缩累计胜率差）+ `lag_A` / `lag_B`（收缩历史战术差） |
# | §1.3 | 落盘后立刻读回 —— `00_design_matrix_lag.csv` 是唯一输入源 |
# | §2 | 泄漏审计：逐队逐日暴力重算 + 日期边界校验 |
# | §3 | 时间折（按日期块切分，训练窗严格早于测试窗）与模型 |
# | §4 | 主结果：6 特征集 × 3 学习器，外层 5 个时间折，内层 3 个时间折调参 |
# | §5 | 事前判据逐条判定 |
# | §6 | 敏感性：历史窗口 / 收缩强度 / 时间折设计 / 折边界 / 固定正则 |
# | §7 | 校准 |
# | §8 | 落盘 |
# | §9 | 图 |
#
# ★ 缓存：`15_cv_results_cache.pkl` 存放全部 CV 结果。缓存键 = 设计矩阵内容 + 特征集 + 网格 + CV 结构 +
# 核心函数源码 + 运行环境版本。改图、改表不必重跑模型；改网格 / 改 CV 结构 / 换环境 → 自动重跑。

# %%
import os, sys, io, json, time, pickle, hashlib, platform, warnings, inspect
from importlib.metadata import version as pkg_version, PackageNotFoundError

import numpy as np
import pandas as pd

try:  # 控制台中文输出；Jupyter 的 OutStream 可能没有 reconfigure
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
warnings.filterwarnings("ignore")

from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
DATA = os.environ.get("CBA_DATA", os.path.join(BASE, "数据清洗"))
OUT = os.environ.get("CBA_RQ2B_OUT", os.path.join(BASE, "RQ2_赛前预测"))
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, "15_cv_results_cache.pkl")
ANCHOR = os.path.join(BASE, "监督基线", "01_baseline_auc.csv")

# ---- 战术与区域定义（与 RQ1 / RQ2a 完全一致）----
TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
ZONES = ["basket%", "mid%", "three%"]
FRQ = [f"diff_{t}_FREQ%" for t in TAC]
INT = [f"diff_INT_{t}_{z[:-1]}" for t in TAC for z in ZONES]

# ---- RQ2b 结构参数（事前固定，不随结果调整）----
MAIN = "L2"
TIME_SPLITS = int(os.environ.get("CBA_TIME_SPLITS", "5"))                    # 外层时间折数
TIME_INITIAL_FRAC = float(os.environ.get("CBA_TIME_INITIAL_FRAC", "0.40"))   # burn-in 比例
INNER_SPLITS = int(os.environ.get("CBA_INNER_SPLITS", "3"))                  # 内层时间折数
LAG_PRIOR_K = float(os.environ.get("CBA_LAG_PRIOR_K", "5"))                  # 收缩强度 k
N_BOOT = int(os.environ.get("CBA_N_BOOT", "2000"))
BOOT_SEED = int(os.environ.get("CBA_BOOT_SEED", "20260215"))
XGB_NJOBS = int(os.environ.get("CBA_XGB_NJOBS", "8"))

# 敏感性设计：写死在这里并进缓存键；改这里必须让缓存失效。
SENS_HISTORY_VARIANTS = (("prior_k", 1), ("prior_k", 3), ("prior_k", 5), ("prior_k", 10),
                         ("window", 10), ("window", 20))
SENS_TIME_DESIGN = ((0.30, 4), (0.30, 5), (0.40, 5), (0.50, 5), (0.40, 6))
FIXED_C_VALUES = (0.002, 0.02)

# 事前约定的判据（写进论文，不因结果改动）
DELTA_MIN = 0.05        # 事前固定的最小实质增量（+0.05）；不因结果调整
CI_LEVEL = 95


def env_fingerprint():
    """运行环境指纹：解释器 + 关键包版本。任一变化都会让模型缓存失效。"""
    import sklearn, xgboost, scipy
    return (f"py{platform.python_version()}|sklearn{sklearn.__version__}|"
            f"xgb{xgboost.__version__}|scipy{scipy.__version__}|"
            f"np{np.__version__}|pd{pd.__version__}")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def safe_std(vals):
    vals = np.asarray(vals, dtype=float)
    return float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0


def auc(yy, s):
    """安全 AUC；子样本只有一个类别时返回 NaN，而不是让程序崩溃。"""
    yy = np.asarray(yy); s = np.asarray(s)
    if len(yy) == 0 or np.unique(yy).size < 2:
        return float("nan")
    return float(roc_auc_score(yy, s))

# %% [markdown]
# ## 研究定位与事前判据
#
# > 这是本文唯一的"赛前预测"主线。
# > RQ2b 只用**本场之前已经形成**的球队历史战术特征，回答"开赛前能预测多少"。
#
#
# ## 事前判据（不因结果改动）
#
# 1. 增量 $\Delta_A = S{+}A_{lag} - S$、$\Delta_B = S{+}B_{lag} - S$ 以**时间折均值**计；
# 2. 只有 $\Delta \ge +0.05$ **且** 比赛级配对 bootstrap 的 95% CI 下限 > 0，才可表述为"初步赛前增量"；
# 3. 若 $\Delta_B > \Delta_A$ 且差值 CI 不含 0，才可表述为"'战术 × 位置'结构在赛前场景仍有增量"；
# 4. 结果不稳定或为负时，如实报告为"同场关联主要来自比赛过程，不可提前获取"。
#
# ## 本版相比 `监督基线` 的三处强化
#
# 1. **时间折按日期块切分**：测试窗总是完整日期，杜绝"同一天的部分比赛进入训练窗"；
# 2. **独立泄漏审计**：对 40 个滞后特征与 `S_pre` 逐队逐日暴力重算，最大绝对差写进 `01_lag_audit.csv`；
# 3. **敏感性显式化**：历史窗口（全部 / 近 10 场 / 近 20 场）、收缩强度 $k$、时间折设计、折边界口径各跑一遍。

# %% [markdown]
# ## 1. 数据与设计矩阵
#
# 输入为 `数据清洗/表1_比赛级_普通.csv` + `表2_比赛级_普通x进阶.csv`，401 场（每场一行，主队视角），
# 标签 `y = 1` 表示主队获胜，最终分差仅用于分档描述，不进入模型。
#
# **本节硬性校验**：标签域、合并空值、无穷值、日期可解析性、`game_id` 唯一性、同队同日多场、分差与比分一致。

# %%
def require_columns(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{name} 缺少必要列：{missing}")


t1_path = os.path.join(DATA, "表1_比赛级_普通.csv")
t2_path = os.path.join(DATA, "表2_比赛级_普通x进阶.csv")
for p in (t1_path, t2_path):
    if not os.path.exists(p):
        raise FileNotFoundError(f"找不到输入文件：{p}")

t1 = pd.read_csv(t1_path, dtype={"date": str})
t2 = pd.read_csv(t2_path, dtype={"game_id": str})
require_columns(t1, ["game_id", "date", "home_team", "away_team",
                     "home_points", "away_points", "home_margin", "home_win"] + FRQ, "表1")
require_columns(t2, ["game_id"] + INT, "表2")

HOME_RAW = ["home_" + c[len("diff_"):] for c in FRQ + INT]
AWAY_RAW = ["away_" + c[len("diff_"):] for c in FRQ + INT]
require_columns(t1, HOME_RAW[:len(FRQ)] + AWAY_RAW[:len(FRQ)], "表1")
require_columns(t2, HOME_RAW[len(FRQ):] + AWAY_RAW[len(FRQ):], "表2")

G = t1.merge(t2[["game_id"] + INT + HOME_RAW[len(FRQ):] + AWAY_RAW[len(FRQ):]],
             on="game_id", how="left", validate="one_to_one")

# ---- 硬断言：坏数据在这里停，不进入模型 ----
assert G["game_id"].notna().all(), "game_id 存在空值"
assert G["game_id"].is_unique, f"game_id 不唯一：{int(G['game_id'].duplicated().sum())} 行"
assert G["home_win"].isin(["win", "lose"]).all(), \
    f"home_win 只能为 win/lose，实际为：{sorted(G['home_win'].dropna().unique())}"

G["date"] = pd.to_datetime(G["date"], errors="raise")
for c in ["home_margin", "home_points", "away_points"]:
    G[c] = pd.to_numeric(G[c], errors="raise")
G[FRQ + INT] = G[FRQ + INT].apply(pd.to_numeric, errors="raise")

feature_na = int(G[FRQ + INT].isna().sum().sum())
assert feature_na == 0, f"合并后 FRQ/INT 存在 {feature_na} 个空值；请检查表1/表2 game_id 覆盖"
assert np.isfinite(G[FRQ + INT].to_numpy(dtype=float)).all(), "FRQ/INT 存在 inf 或非法数值"
assert np.isfinite(G["home_margin"].to_numpy(dtype=float)).all(), "home_margin 存在非法数值"
assert ((G.home_points - G.away_points) == G.home_margin).all(), "分差与比分不一致"

G["y"] = (G.home_win == "win").astype(int)
G = G.sort_values(["date", "game_id"], kind="mergesort").reset_index(drop=True)

# S_pre 与滞后特征都依赖时间顺序；同队同日多场时必须显式拒绝。
team_day = pd.concat([
    G[["date", "home_team"]].rename(columns={"home_team": "team"}),
    G[["date", "away_team"]].rename(columns={"away_team": "team"}),
], ignore_index=True)
assert not team_day.duplicated(["date", "team"]).any(), \
    "存在同一球队同一日期多场记录；row 顺序不足以保证严格赛前口径，需改用真实开赛时间"

y = G.y.values.astype(float)
cl = (G.home_margin.abs() <= 5).values
print(f"[data] {len(G)} 场 | {G.date.min():%Y-%m-%d} → {G.date.max():%Y-%m-%d} | 日期数 {G.date.nunique()}")
print(f"[data] 主胜 {int(y.sum())} ({y.mean():.1%}) | 焦灼(≤5) {int(cl.sum())} | 大分差 {int((~cl).sum())}")
print(f"[env ] {env_fingerprint()}")
print(f"[cols] A 特征 {len(FRQ)} 列 | B 特征 {len(INT)} 列 | 空值 0 | 标签与日期校验通过")

# %% [markdown]
# ### 1.2 严格赛前特征
#
# **`S_pre`（实力基线）**：对每场比赛 $g$、焦点球队 $t$、对手 $o$，
#
# $$ \hat p_t^{(g)} = \frac{W_t^{(g)} + 1}{N_t^{(g)} + 2}, \qquad S_{pre} = \hat p_{home}^{(g)} - \hat p_{away}^{(g)} $$
#
# 其中 $W_t^{(g)}, N_t^{(g)}$ 只统计**日期严格早于** $g$ 的比赛（Beta(1,1) 后验均值，起到收缩作用）。
#
# **滞后战术差（A_lag / B_lag）**：分别读取球队自身的主场或客场原始值，取本场之前的累计和；
# 再向只用更早比赛估计的联盟均值 $\mu_{c,<g}$ 收缩，最后取主客两队之差：
#
# $$ \bar x_{t,g}^{(c)} = \frac{\sum_{h:\,d_h < d_g} x_{t,h}^{(c)} + k\mu_{c,<g}}{N_{t,g} + k},
# \qquad lag_g^{(c)} = \bar x_{home,g}^{(c)} - \bar x_{away,g}^{(c)} $$
#
# $k=5$ 是 5 个球队—场次的先验权重。不能滚动“带主客符号的 diff”：那记录的是相对当轮对手的差值，
# 不是球队自身战术水平；也不能向 0 收缩，因为 0 表示未使用该战术，而不是中性先验。

# %%
def _signed_long(df, cols):
    """球队—场次长表：主队侧记 +value，客队侧记 -value。"""
    h = df[["game_id", "date", "home_team"] + cols].rename(columns={"home_team": "team"}).copy()
    h["side"] = "home"
    a = df[["game_id", "date", "away_team"] + cols].rename(columns={"away_team": "team"}).copy()
    if cols:
        a[cols] = -a[cols]
    a["side"] = "away"
    long = pd.concat([h, a], ignore_index=True)
    assert not long.duplicated(["team", "date"]).any(), \
        "同队同日多场：严格赛前口径需要真实开赛时间"
    return long.sort_values(["team", "date"], kind="mergesort").reset_index(drop=True)


def add_pre_game_strength(df):
    """S_pre：只用日期严格早于本场的比赛。返回 (S_pre, 长表)。"""
    h = df[["game_id", "date", "home_team", "y"]].copy()
    h.columns = ["game_id", "date", "team", "win"]
    h["side"] = "home"
    a = df[["game_id", "date", "away_team", "y"]].copy()
    a.columns = ["game_id", "date", "team", "win"]
    a["win"] = 1.0 - a["win"]
    a["side"] = "away"
    rec = pd.concat([h, a], ignore_index=True)
    assert not rec.duplicated(["team", "date"]).any()

    rec = rec.sort_values(["team", "date"], kind="mergesort").reset_index(drop=True)
    grp = rec.groupby("team", sort=False)
    prev_w = grp["win"].cumsum() - rec["win"]
    prev_n = grp.cumcount().astype(float)
    rec["rr"] = (prev_w + 1.0) / (prev_n + 2.0)

    hv = rec.loc[rec.side == "home"].set_index("game_id")["rr"]
    av = rec.loc[rec.side == "away"].set_index("game_id")["rr"]
    s_pre = (df["game_id"].map(hv) - df["game_id"].map(av)).to_numpy(float)
    return s_pre, rec


# ---- 严格赛前口径的两个不变量（改这段前先读）----
# 1) 球队历史必须 groupby("team") 累加：同日其他球队的行在别的组，不能进入本队特征。
# 2) 联盟均值必须 groupby("date").sum().cumsum().shift(1)：先按日聚合，再 shift 一天，
#    把当前比赛日整天排除；禁止改成全局 cumsum/expanding，否则同日多队会互相看见。
# 同队同日多场由下面的 assert 拒绝；这不是普通数据检查，是 cumsum 能按日期安全累加的前置条件。
def add_lagged_diff(df, cols, prior_k=LAG_PRIOR_K, window=None):
    """由球队自身的原始主场/客场值构造严格赛前历史差；返回 lag_<列名>。

    不能对 diff 加主客符号后滚动：那只是“本队减当轮对手”的差值，并非本队战术水平。
    每队历史均值向仅由更早比赛估计的联盟均值收缩，避免把 0 错当成“无信息”的战术先验。
    window=None 表示使用该队全部历史；否则只用最近 window 场。
    """
    base = ["game_id", "date"]
    hcols = ["home_" + c[len("diff_"):] for c in cols]
    acols = ["away_" + c[len("diff_"):] for c in cols]
    require_columns(df, hcols + acols, "滞后特征输入")
    h = df[base + ["home_team"] + hcols].rename(
        columns={"home_team": "team", **dict(zip(hcols, cols))}).copy()
    a = df[base + ["away_team"] + acols].rename(
        columns={"away_team": "team", **dict(zip(acols, cols))}).copy()
    h["side"] = "home"
    a["side"] = "away"
    long = pd.concat([h, a], ignore_index=True).sort_values(["team", "date"], kind="mergesort")
    assert not long.duplicated(["team", "date"]).any(), "同队同日多场需要真实开赛时间"

    out = {}
    for c in cols:
        if window is None:
            prev_sum = long.groupby("team", sort=False)[c].cumsum() - long[c]
            prev_n = long.groupby("team", sort=False).cumcount().astype(float)
        else:
            prev_sum = long.groupby("team", sort=False)[c].transform(
                lambda v: v.rolling(window, min_periods=1).sum().shift(1)).fillna(0.0)
            prev_n = long.groupby("team", sort=False)[c].transform(
                lambda v: v.rolling(window, min_periods=1).count().shift(1)).fillna(0.0)

        daily_sum = long.groupby("date")[c].sum().sort_index()
        daily_n = long.groupby("date").size().sort_index()
        league_sum = daily_sum.cumsum().shift(1, fill_value=0.0)
        league_n = daily_n.cumsum().shift(1, fill_value=0.0)
        league_mean = league_sum.div(league_n.replace(0, np.nan)).fillna(0.0)
        prior_mean = long["date"].map(league_mean).to_numpy(float)
        long["_v"] = (prev_sum.to_numpy(float) + prior_k * prior_mean) / (prev_n.to_numpy(float) + prior_k)
        piv = long.pivot(index="game_id", columns="side", values="_v")
        out[f"lag_{c}"] = (df["game_id"].map(piv["home"]) - df["game_id"].map(piv["away"])).to_numpy(float)
    return pd.DataFrame(out, index=df.index)


def team_prior_counts(df):
    """每场主/客两队在赛前各有多少场历史（用于审计早期样本密度）。"""
    long = _signed_long(df, [])
    long["prior_n"] = long.groupby("team", sort=False).cumcount()
    hv = long.loc[long.side == "home"].set_index("game_id")["prior_n"]
    av = long.loc[long.side == "away"].set_index("game_id")["prior_n"]
    return df["game_id"].map(hv).to_numpy(int), df["game_id"].map(av).to_numpy(int)


LAG_FRQ = [f"lag_{c}" for c in FRQ]
LAG_INT = [f"lag_{c}" for c in INT]
LAG_COLS = LAG_FRQ + LAG_INT

# RQ2b 的 6 个赛前特征集：S 是分母，A_lag/B_lag 是两种战术表示。
FEATURE_SETS = [("S", ["S_pre"]),
                ("A_lag", LAG_FRQ),
                ("B_lag", LAG_INT),
                ("S+A_lag", ["S_pre"] + LAG_FRQ),
                ("S+B_lag", ["S_pre"] + LAG_INT),
                ("S+A+B_lag", ["S_pre"] + LAG_FRQ + LAG_INT)]
FS_NAMES = [f for f, _ in FEATURE_SETS]

G["S_pre"], _strength_long = add_pre_game_strength(G)
_lag_all = add_lagged_diff(G, FRQ + INT, LAG_PRIOR_K)
assert list(_lag_all.columns) == LAG_COLS, (list(_lag_all.columns), LAG_COLS)
G[LAG_COLS] = _lag_all[LAG_COLS]
HOME_PRIOR_N, AWAY_PRIOR_N = team_prior_counts(G)

assert G["S_pre"].notna().all(), "S_pre 存在空值"
assert not G[LAG_COLS].isna().any().any(), "滞后特征存在空值"
assert np.isfinite(G[["S_pre"] + LAG_COLS].to_numpy(float)).all(), "赛前特征存在非法数值"
assert G.date.is_monotonic_increasing, "设计矩阵未按日期排序"

print(f"[S   ] range [{G.S_pre.min():+.3f}, {G.S_pre.max():+.3f}] | SD {G.S_pre.std(ddof=0):.4f} | mean {G.S_pre.mean():+.4f}")
print(f"[lag ] prior_k={LAG_PRIOR_K:g} | lag_A range [{G[LAG_FRQ].min().min():+.4f}, {G[LAG_FRQ].max().max():+.4f}] | "
      f"lag_B range [{G[LAG_INT].min().min():+.4f}, {G[LAG_INT].max().max():+.4f}]")
print(f"[hist] 赛前历史 0 场的球队侧 {int((HOME_PRIOR_N == 0).sum() + (AWAY_PRIOR_N == 0).sum())} / {2 * len(G)}"
      f" | 中位赛前历史 {int(np.median(np.r_[HOME_PRIOR_N, AWAY_PRIOR_N]))} 场"
      f" | 主队赛前历史 min/median/max = {HOME_PRIOR_N.min()}/{int(np.median(HOME_PRIOR_N))}/{HOME_PRIOR_N.max()}")

# %% [markdown]
# ### 1.3 设计矩阵落盘后立刻读回——它是唯一输入源
#
# 同一个设计矩阵若有两个来源（现算一份、下游读 CSV 另一份），浮点往返的极小差异可能翻转内层调参。
# 因此这里**先落盘、再读回**。
#
# 关键设计：`00_design_matrix_lag.csv` 里**没有任何同场战术列**（40 个 `diff_` 一个都不在）。
# 这样即使下游误用，也无法把本场信息带进模型；同场列只在审计函数内部临时使用。

# %%
COLS_OUT = ["game_id", "date", "home_team", "away_team", "home_points", "away_points",
            "home_margin", "y", "S_pre"] + LAG_COLS
G_RAW = G.copy()   # 含同场 diff 列，仅供审计与敏感性重建使用；永不进入模型
G[COLS_OUT].to_csv(os.path.join(OUT, "00_design_matrix_lag.csv"), index=False, encoding="utf-8-sig")

G = pd.read_csv(os.path.join(OUT, "00_design_matrix_lag.csv"))
G["date"] = pd.to_datetime(G["date"], errors="raise")
y = G.y.values.astype(float)
cl = (G.home_margin.abs() <= 5).values

require_columns(G, COLS_OUT, "00_design_matrix_lag")
assert G["game_id"].is_unique
assert y.size == len(G) and np.isin(y, [0.0, 1.0]).all()
assert not G[["S_pre"] + LAG_COLS].isna().any().any()
assert np.isfinite(G[["S_pre"] + LAG_COLS].to_numpy(float)).all()
assert G["date"].is_monotonic_increasing, "读回后的设计矩阵未按日期排序"
assert not (set(FRQ) & set(G.columns)), "设计矩阵出现同场战术列，赛前口径被破坏"
assert not (set(INT) & set(G.columns)), "设计矩阵出现同场交互列，赛前口径被破坏"
assert (G_RAW.game_id.values == G.game_id.values).all(), "读回后行序与原始数据不一致"

DATA_HASH = hashlib.sha256(pd.util.hash_pandas_object(G, index=False).values.tobytes()).hexdigest()[:16]
print(f"[write+reload] 00_design_matrix_lag.csv  {G.shape} | data_hash={DATA_HASH}")
print(f"[guard] 同场战术列 0 个 | 列清单：game_id/date/球队/比分/分差/y/S_pre + {len(LAG_COLS)} 个 lag_ 特征")

# %% [markdown]
# ## 2. 泄漏审计：证明"赛前"不是一句口头承诺
#
# 审计做三件事，全部写进 `01_lag_audit.csv`：
#
# 1. **逐队逐日暴力重算**：对每支球队的每个比赛日，直接筛 `date < d` 的原始记录重算 40 个滞后特征与 `S_pre`，
#    与设计矩阵中的值逐场比对，报告最大绝对差（应为 0）；
# 2. **折边界校验**：每个时间折的训练窗最后一天必须早于测试窗第一天，且没有日期同时出现在训练窗与测试窗；
# 3. **对照口径**：把"按行号切折"（同日比赛可能被拆到训练/测试两侧）作为反例跑一遍，量化其后果。

# %%
def _teams(df):
    return sorted(set(df.home_team.astype(str)) | set(df.away_team.astype(str)))


def brute_force_prior(df, cols, prior_k=LAG_PRIOR_K):
    """独立重算球队自身历史值，并向 date < d 的联盟均值收缩。"""
    hcols = ["home_" + c[len("diff_"):] for c in cols]
    acols = ["away_" + c[len("diff_"):] for c in cols]
    res = {}
    for tm in _teams(df):
        sub = df[(df.home_team == tm) | (df.away_team == tm)]
        for d in sorted(sub.date.unique()):
            past = df[df.date < d]
            h = past[past.home_team == tm]
            a = past[past.away_team == tm]
            n = len(h) + len(a)
            sums = h[hcols].sum().to_numpy(float) + a[acols].sum().to_numpy(float)
            if len(past):
                league_mean = (past[hcols].sum().to_numpy(float) +
                               past[acols].sum().to_numpy(float)) / (2.0 * len(past))
            else:
                league_mean = np.zeros(len(cols))
            res[(tm, d)] = (sums + prior_k * league_mean) / (n + prior_k)
    return res


def brute_force_strength(df):
    res = {}
    for tm in _teams(df):
        sub = df[(df.home_team == tm) | (df.away_team == tm)]
        for d in sorted(sub.date.unique()):
            past = df[df.date < d]
            h = past[past.home_team == tm]
            a = past[past.away_team == tm]
            w = float(h.y.sum() + (1.0 - a.y).sum())
            n = len(h) + len(a)
            res[(tm, d)] = (w + 1.0) / (n + 2.0)
    return res


brute_lag = brute_force_prior(G_RAW, FRQ + INT, LAG_PRIOR_K)
brute_s = brute_force_strength(G_RAW)

max_lag_diff = 0.0
lag_mat = G[LAG_COLS].to_numpy(float)
for i, (ht, at, d) in enumerate(zip(G.home_team.astype(str), G.away_team.astype(str), G.date)):
    expect = brute_lag[(ht, d)] - brute_lag[(at, d)]
    max_lag_diff = max(max_lag_diff, float(np.max(np.abs(expect - lag_mat[i]))))

s_expect = np.array([brute_s[(h, d)] - brute_s[(a, d)]
                     for h, a, d in zip(G.home_team.astype(str), G.away_team.astype(str), G.date)])
max_s_diff = float(np.max(np.abs(s_expect - G.S_pre.to_numpy(float))))

print(f"[audit] 暴力重算 {len(LAG_COLS)} 个滞后特征：最大绝对差 = {max_lag_diff:.3e}")
print(f"[audit] 暴力重算 S_pre：最大绝对差 = {max_s_diff:.3e}")
assert max_lag_diff < 1e-12, "滞后特征与暴力重算不一致"
assert max_s_diff < 1e-12, "S_pre 与暴力重算不一致"

# %% [markdown]
# ### 2.2 时间折：按日期块切分
#
# `make_time_folds` 只允许在**日期块之间**下刀：测试窗从某天第一场开始、到某天最后一场结束。
# 这与"按行号切"的区别是：同一天的比赛要么全在训练窗、要么全在测试窗，不会一半训练一半测试。

# %%
def make_time_folds(dates, n_splits, initial_frac=TIME_INITIAL_FRAC):
    """expanding-window 时间折，切点落在日期边界。

    返回 [{'fold','train','test','train_start','train_end','test_start','test_end'}]。
    """
    d = pd.to_datetime(pd.Series(np.asarray(dates))).reset_index(drop=True)
    n = len(d)
    if n_splits < 1:
        raise ValueError("n_splits 必须 >= 1")
    if not d.is_monotonic_increasing:
        raise ValueError("dates 必须按时间升序")
    _, counts = np.unique(d.values, return_counts=True)
    cum = np.cumsum(counts)
    if len(cum) < n_splits + 1:
        raise ValueError(f"日期块数 {len(cum)} 不足以生成 {n_splits} 个时间折")

    target = int(np.floor(n * initial_frac))
    start_pos = int(np.searchsorted(cum, max(target, 1), side="left"))
    start_pos = min(start_pos, len(cum) - n_splits - 1)
    start_pos = max(start_pos, 0)

    edges = [int(cum[start_pos])]
    for i in range(1, n_splits):
        want = edges[0] + (n - edges[0]) * i / n_splits
        upper = len(cum) - (n_splits - i) - 1          # 给后面每个折至少留一个日期块
        lo = int(np.searchsorted(cum, edges[-1], side="right"))
        cand_idx = [j for j in range(lo, upper + 1) if j < len(cum) - 1]
        if not cand_idx:
            edges.append(edges[-1] + 1)
        else:
            j = min(cand_idx, key=lambda jj: abs(int(cum[jj]) - want))
            edges.append(int(cum[j]))
    edges.append(n)
    assert all(edges[i] < edges[i + 1] for i in range(len(edges) - 1)), "时间折边界未严格递增"

    folds = []
    for i in range(n_splits):
        folds.append({"fold": i + 1,
                      "train": np.arange(0, edges[i]),
                      "test": np.arange(edges[i], edges[i + 1]),
                      "train_start": d.iloc[0], "train_end": d.iloc[edges[i] - 1],
                      "test_start": d.iloc[edges[i]], "test_end": d.iloc[edges[i + 1] - 1]})
    return folds


def row_order_folds(dates, n_splits, initial_frac=TIME_INITIAL_FRAC):
    """对照口径：按行号切折（同日比赛可能被拆到训练/测试两侧）。"""
    n = len(dates)
    start = int(np.floor(n * initial_frac))
    edges = [start] + [int(round(start + (n - start) * i / n_splits)) for i in range(1, n_splits)] + [n]
    return [{"fold": i + 1, "train": np.arange(0, edges[i]), "test": np.arange(edges[i], edges[i + 1]),
             "train_start": dates[0], "train_end": dates[edges[i] - 1],
             "test_start": dates[edges[i]], "test_end": dates[edges[i + 1] - 1]} for i in range(n_splits)]


FOLDS = make_time_folds(G.date.values, TIME_SPLITS, TIME_INITIAL_FRAC)

rows02, split_date_counts = [], []
for f in FOLDS:
    tr, te = f["train"], f["test"]
    assert tr.max() < te.min(), f"第 {f['fold']} 折训练窗未早于测试窗"
    assert G.date.iloc[tr].max() < G.date.iloc[te].min(), f"第 {f['fold']} 折训练/测试日期重叠"
    shared = set(G.date.iloc[tr].unique()) & set(G.date.iloc[te].unique())
    assert not shared, f"第 {f['fold']} 折有 {len(shared)} 个日期被拆到训练窗与测试窗"
    rows02.append({"折": f["fold"],
                   "训练开始": f"{G.date.iloc[tr].min():%Y-%m-%d}",
                   "训练结束": f"{G.date.iloc[tr].max():%Y-%m-%d}",
                   "测试开始": f"{f['test_start']:%Y-%m-%d}",
                   "测试结束": f"{f['test_end']:%Y-%m-%d}",
                   "训练场数": len(tr), "测试场数": len(te),
                   "测试主胜": int(y[te].sum()), "测试主胜率": float(y[te].mean())})

FOLD_TAB = pd.DataFrame(rows02)
FOLD_TAB.to_csv(os.path.join(OUT, "02_time_folds.csv"), index=False, encoding="utf-8-sig")
print(f"[cv  ] {TIME_SPLITS} 个外层时间折 | burn-in {TIME_INITIAL_FRAC:.0%} = {len(FOLDS[0]['train'])} 场"
      f" | 每折测试 {FOLD_TAB['测试场数'].min()}–{FOLD_TAB['测试场数'].max()} 场"
      f" | 测试总场数 {int(FOLD_TAB['测试场数'].sum())}")
print(FOLD_TAB.to_string(index=False))

# 对照口径：按行号切折时，有多少日期被拆开、多少场次的折归属不同
NAIVE_FOLDS = row_order_folds(G.date.values, TIME_SPLITS, TIME_INITIAL_FRAC)
naive_split_dates = 0
for f in NAIVE_FOLDS:
    naive_split_dates += len(set(G.date.iloc[f["train"]].unique()) & set(G.date.iloc[f["test"]].unique()))
date_fold = np.zeros(len(G), dtype=int)
naive_fold = np.zeros(len(G), dtype=int)
for f in FOLDS:
    date_fold[f["test"]] = f["fold"]
for f in NAIVE_FOLDS:
    naive_fold[f["test"]] = f["fold"]
in_test = date_fold > 0
naive_fold_shift = int((date_fold[in_test] != naive_fold[in_test]).sum())


# ---- 独立审计：每一行都从 G / FOLDS / TEAM_DAY 重算，不引用上面的 assert ----
# TEAM_DAY 只用于审计，不进入模型；不从 _signed_long 复用，避免把 assert 当审计结果。
TEAM_DAY = pd.concat([
    G[["game_id", "date", "home_team"]].rename(columns={"home_team": "team"}).assign(side="home"),
    G[["game_id", "date", "away_team"]].rename(columns={"away_team": "team"}).assign(side="away"),
], ignore_index=True).sort_values(["team", "date"], kind="mergesort").reset_index(drop=True)

same_game_cols = int(sum(c in G.columns for c in FRQ + INT))
team_day_dup = int(TEAM_DAY.duplicated(["team", "date"]).sum())
same_day_multi = int((G.groupby("date").size() > 1).sum())

split_dates = 0
for f in FOLDS:
    split_dates += len(set(G.date.iloc[f["train"]].unique()) &
                       set(G.date.iloc[f["test"]].unique()))

bad_order = 0
for f in FOLDS:
    if G.date.iloc[f["train"]].max() >= G.date.iloc[f["test"]].min():
        bad_order += 1

TEAM_DAY["prior_n"] = TEAM_DAY.groupby("team", sort=False).cumcount()
prior = TEAM_DAY.pivot(index="game_id", columns="side", values="prior_n")
zero_prior = int((prior["home"] == 0).sum() + (prior["away"] == 0).sum())


def audit_row(item, value, threshold, passed, note):
    flag = "记录" if passed is None else ("是" if bool(passed) else "否")
    return {"检查项": item, "结果": value, "阈值": threshold, "通过": flag, "说明": note}


AUDIT = pd.DataFrame([
    audit_row("设计矩阵同场战术列数", same_game_cols, "0", same_game_cols == 0,
              "从 G.columns 重算，不引用任何 assert"),
    audit_row("滞后特征暴力重算最大绝对差", f"{max_lag_diff:.3e}", "<1e-12", max_lag_diff < 1e-12,
              "对每支球队每个比赛日直接筛 date<d 重算 40 个滞后特征后逐场比对"),
    audit_row("S_pre 暴力重算最大绝对差", f"{max_s_diff:.3e}", "<1e-12", max_s_diff < 1e-12,
              "同样只用 date<d 的比赛重算收缩胜率"),
    audit_row("同队同日多场", team_day_dup, "0", team_day_dup == 0,
              "从 TEAM_DAY 重算；出现即需要真实开赛时间才能保证赛前口径"),
    audit_row("日期被拆到训练/测试两侧的时间折数", split_dates, "0", split_dates == 0,
              "从 FOLDS 与 G.date 重算，不引用切折循环里的 assert"),
    audit_row("训练窗晚于测试窗的时间折数", bad_order, "0", bad_order == 0,
              "从 FOLDS 与 G.date 重算，不引用切折循环里的 assert"),
    audit_row("赛前历史 0 场的球队侧", zero_prior, "记录", None,
              "从 TEAM_DAY 重算；首场比赛无历史，收缩项使其特征值取 0 附近而非缺失"),
    audit_row("同日多队多场的比赛日数", same_day_multi, "记录", None,
              "记录：同日多场确实存在，用于说明特征审计不是空转"),
    audit_row("对照口径：按行号切折时被拆分的日期数", naive_split_dates, "记录", None,
              "反例口径，用于 §6 的折边界对照"),
    audit_row("对照口径：折归属不同的场次数", naive_fold_shift, "记录", None,
              "与按日期块切折相比，测试折归属发生变化的场次数"),
])
AUDIT.to_csv(os.path.join(OUT, "01_lag_audit.csv"), index=False, encoding="utf-8-sig")
print(f"\n[audit] 01_lag_audit.csv 已写出 | 按行号切折会拆开 {naive_split_dates} 个日期、改变 {naive_fold_shift} 场的折归属")

# %% [markdown]
# ## 3. 模型与验证设计
#
# | 学习器 | 固定项 | 调节的容量旋钮 | 网格 |
# |---|---|---|---|
# | **L2（主模型）** | `penalty=l2, solver=lbfgs, max_iter=2000` | 正则强度 `C` | 11 档（0.002–5.0） |
# | XGBoost | `lr=0.05`、`min_child_weight=3`、`subsample=0.8`、`colsample_bytree=0.8`、`reg_lambda=1` | 树数 × 深度 | `n_estimators` 50/100/200 × `max_depth` 1/2/3 |
# | 随机森林 | 200 棵、`max_features=sqrt` | 深度 × 叶节点 | `max_depth` 2/3/5/None × `min_samples_leaf` 10/20/40 |
#
# 树模型网格变大后，内层拟合次数约为原来的 3–4 倍；这是为了让模型族对照不被单点超参拖累，主证据仍是 L2 的折外增量。
#
# 内层调参也使用**时间折**（训练窗内部的早期 50% 起步、3 折），不使用随机 `KFold`：
# 只要用到随机折，超参就可能被"未来比赛"选出。

# %%
L2_FIXED = dict(penalty="l2", solver="lbfgs", max_iter=2000)
L2_GRID = {"clf__C": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]}

# XGBoost：lr 固定 0.05，树数与深度一起交给内层时间 CV 选；不再固定 100 棵。
XGB_FIXED = dict(objective="binary:logistic", learning_rate=0.05,
                 min_child_weight=3, gamma=0.0, subsample=0.8, colsample_bytree=0.8,
                 reg_lambda=1.0, n_jobs=XGB_NJOBS, random_state=0,
                 eval_metric="logloss", verbosity=0)
XGB_GRID = {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [1, 2, 3]}

# 随机森林：深度与叶节点一起调；max_depth=None 表示不限制。
RF_FIXED = dict(n_estimators=200, max_features="sqrt", n_jobs=1, random_state=0)
RF_GRID = {"clf__max_depth": [2, 3, 5, None], "clf__min_samples_leaf": [10, 20, 40]}


def l2_clf(**kw):  return LogisticRegression(**{**L2_FIXED, **kw})
def xgb_clf(**kw): return XGBClassifier(**{**XGB_FIXED, **kw})
def rf_clf(**kw):  return RandomForestClassifier(**{**RF_FIXED, **kw})


# (构造器, 网格, 是否标准化)。树模型对量纲不敏感，故不标准化；L2 必须标准化。
LEARNERS = {"L2": (l2_clf, L2_GRID, True),
            "XGBoost": (xgb_clf, XGB_GRID, False),
            "RF": (rf_clf, RF_GRID, False)}

N_WARN = [0]


def _inner_pairs(dates_tr, y_tr, inner_splits):
    pairs = []
    for f in make_time_folds(dates_tr, inner_splits, 0.5):
        if np.unique(y_tr[f["train"]]).size < 2 or np.unique(y_tr[f["test"]]).size < 2:
            continue
        pairs.append((f["train"], f["test"]))
    if len(pairs) < 2:
        raise ValueError(f"内层时间折有效折数不足（{len(pairs)}）；请检查 windows 是否过窄")
    return pairs


def time_cv(X, yy, dates, folds, make_clf, grid, scale, inner_splits=INNER_SPLITS):
    """rolling-origin 时间 CV：返回时间 OOF 概率、逐折 AUC、选中超参、测试掩码。"""
    n = len(yy)
    oof = np.full(n, np.nan)
    per_fold, picks = [], []
    for f in folds:
        tr, te = f["train"], f["test"]
        pairs = _inner_pairs(dates[tr], yy[tr], inner_splits)
        pipe = Pipeline([("sc", StandardScaler()), ("clf", make_clf())] if scale
                        else [("clf", make_clf())])
        gs = GridSearchCV(pipe, grid, cv=pairs, scoring="roc_auc", n_jobs=1, refit=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gs.fit(X[tr], yy[tr])
        N_WARN[0] += sum(1 for w in caught if "Convergence" in type(w.message).__name__)
        oof[te] = gs.predict_proba(X[te])[:, 1]
        per_fold.append(auc(yy[te], oof[te]))
        picks.append({k.replace("clf__", ""): v for k, v in gs.best_params_.items()})
    return {"oof": oof, "fold_auc": per_fold, "picks": picks, "mask": ~np.isnan(oof)}


def run_learner_sets(df, yy, folds, sets, learner_keys=None):
    """在给定折上跑 特征集 × 学习器，返回嵌套字典。"""
    learner_keys = list(LEARNERS) if learner_keys is None else learner_keys
    out = {}
    for lname in learner_keys:
        make_clf, grid, scale = LEARNERS[lname]
        out[lname] = {}
        for fname, cols in sets:
            t0 = time.time()
            res = time_cv(df[cols].to_numpy(float), yy, df.date.values, folds,
                          make_clf, grid, scale)
            out[lname][fname] = res
            print(f"    [{lname:7} × {fname:7}] {time.time() - t0:5.1f}s | "
                  f"fold AUC {np.mean(res['fold_auc']):.4f}±{safe_std(res['fold_auc']):.4f} | "
                  f"pooled {auc(yy[res['mask']], res['oof'][res['mask']]):.4f}")
    return out


def time_cv_fixed(X, yy, folds, C):
    """固定正则强度、不做内层调参的 rolling-origin 时间 CV（用于排除调参假象）。"""
    n = len(yy)
    oof = np.full(n, np.nan)
    per_fold = []
    for f in folds:
        tr, te = f["train"], f["test"]
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=2000))])
        pipe.fit(X[tr], yy[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
        per_fold.append(auc(yy[te], oof[te]))
    return {"oof": oof, "fold_auc": per_fold, "mask": ~np.isnan(oof)}

# %% [markdown]
# ## 4. 主结果：6 个赛前特征集 × 3 个学习器
#
# 主指标是**外层时间折 AUC 的均值 ± SD**（每折是一个完整的时间窗）；pooled time-OOF AUC 只作补充，
# 因为它把不同折的预测概率混在一起，折间基准率差异会带来额外噪声。

# %%
CACHE_FNS = (_inner_pairs, time_cv, time_cv_fixed, run_learner_sets,
             make_time_folds, row_order_folds, add_lagged_diff, add_pre_game_strength,
             l2_clf, xgb_clf, rf_clf, auc, safe_std)


def cache_key():
    h = hashlib.sha256()
    h.update(b"rq2b-cache-v4-all-model-fns")
    h.update(pd.util.hash_pandas_object(G, index=False).values.tobytes())
    for obj in (L2_FIXED, L2_GRID, XGB_FIXED, XGB_GRID, RF_FIXED, RF_GRID):
        h.update(repr(sorted(obj.items(), key=lambda kv: kv[0])).encode("utf-8"))
    h.update(repr(FEATURE_SETS).encode("utf-8"))
    h.update(repr([(k, v[0].__name__, sorted(v[1]), v[2]) for k, v in LEARNERS.items()]).encode("utf-8"))
    h.update(repr((TIME_SPLITS, TIME_INITIAL_FRAC, INNER_SPLITS, LAG_PRIOR_K,
                   N_BOOT, BOOT_SEED)).encode("utf-8"))
    h.update(repr((SENS_HISTORY_VARIANTS, SENS_TIME_DESIGN, FIXED_C_VALUES)).encode("utf-8"))
    for fn in CACHE_FNS:
        try:
            h.update(inspect.getsource(fn).encode("utf-8"))
        except (OSError, TypeError):
            h.update(repr(getattr(fn, "__code__", None).co_code).encode("utf-8"))
    h.update(env_fingerprint().encode("utf-8"))
    return h.hexdigest()[:16]


def load_cache(key):
    if not os.path.exists(CACHE):
        print("[cache] 无缓存文件 → 需要完整跑一次模型")
        return None
    try:
        with open(CACHE, "rb") as f:
            obj = pickle.load(f)
    except Exception as e:
        print(f"[cache] 缓存不可读（{type(e).__name__}）→ 视为未命中")
        return None
    if obj.get("key") != key:
        print(f"[cache] 键不匹配 → 重跑模型\n        旧 {obj.get('key')}  新 {key}")
        return None
    return obj


def save_cache(obj):
    tmp = CACHE + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, CACHE)


def print_cache_summary(obj):
    """缓存命中时打印主结果与固定正则摘要，避免只知道命中、不知道内容。"""
    rows = []
    for fname, _ in FEATURE_SETS:
        r = obj["main"][MAIN][fname]
        rows.append({"特征集": fname,
                     "L2 时间折AUC均值": float(np.mean(r["fold_auc"])),
                     "L2 时间折AUC_SD": safe_std(r["fold_auc"]),
                     "L2 pooled": auc(y[r["mask"]], r["oof"][r["mask"]])})
    print("===== 缓存内容：L2 主结果 =====")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    fx = obj["fixed_c"].pivot(index="特征集", columns="C", values="时间折AUC均值").reindex(FS_NAMES)
    print("\n===== 缓存内容：固定正则（时间折AUC均值）=====")
    print(fx.round(4).to_string())


KEY = cache_key()
if "--check" in sys.argv:
    obj = load_cache(KEY)
    print(f"[cache] 当前键 {KEY} | 状态：{'命中' if obj else '未命中'}")
    if obj is not None:
        print_cache_summary(obj)
    sys.exit(0)

cached = load_cache(KEY)
if cached is None:
    t_all = time.time()
    N_WARN[0] = 0
    print("[run ] 主分析：6 特征集 × 3 学习器 × 5 时间折")
    MAIN_RES = run_learner_sets(G, y, FOLDS, FEATURE_SETS)

    print("\n[run ] 敏感性 1/4：历史窗口与收缩强度（L2）")
    SENS_HISTORY_ROWS = []
    for kind, val in SENS_HISTORY_VARIANTS:
        prior_k, window = (val, None) if kind == "prior_k" else (LAG_PRIOR_K, val)
        d = G_RAW.copy()
        _lag_s = add_lagged_diff(G_RAW, FRQ + INT, prior_k=prior_k, window=window)
        assert list(_lag_s.columns) == LAG_COLS, (list(_lag_s.columns), LAG_COLS)
        d[LAG_COLS] = _lag_s[LAG_COLS]
        res = run_learner_sets(d, y, FOLDS,
                               [s for s in FEATURE_SETS if s[0] in ("S+A_lag", "S+B_lag")],
                               learner_keys=["L2"])["L2"]
        for fname, r in res.items():
            SENS_HISTORY_ROWS.append({
                "敏感维度": "收缩强度 k" if kind == "prior_k" else "历史窗口",
                "取值": str(val), "特征集": fname,
                "时间折AUC均值": float(np.mean(r["fold_auc"])),
                "时间折AUC_SD": safe_std(r["fold_auc"]),
                "pooled_time_OOF_AUC": auc(y[r["mask"]], r["oof"][r["mask"]]),
                "测试场数": int(r["mask"].sum())})

    print("\n[run ] 敏感性 2/4：时间折设计（L2）")
    SENS_TIME_ROWS = []
    for frac, ns in SENS_TIME_DESIGN:
        folds = make_time_folds(G.date.values, ns, frac)
        res = run_learner_sets(G, y, folds,
                               [s for s in FEATURE_SETS if s[0] in ("S", "S+A_lag", "S+B_lag")],
                               learner_keys=["L2"])["L2"]
        for fname, r in res.items():
            SENS_TIME_ROWS.append({
                "burn_in比例": frac, "时间折数": ns, "特征集": fname,
                "时间折AUC均值": float(np.mean(r["fold_auc"])),
                "时间折AUC_SD": safe_std(r["fold_auc"]),
                "pooled_time_OOF_AUC": auc(y[r["mask"]], r["oof"][r["mask"]]),
                "测试场数": int(r["mask"].sum())})

    print("\n[run ] 敏感性 3/4：折边界口径（按行号 vs 按日期块，L2）")
    FOLD_BOUNDARY_ROWS = []
    naive_res = run_learner_sets(G, y, NAIVE_FOLDS,
                                 [s for s in FEATURE_SETS if s[0] in ("S", "S+A_lag", "S+B_lag")],
                                 learner_keys=["L2"])["L2"]
    for fname, r in naive_res.items():
        FOLD_BOUNDARY_ROWS.append({
            "切分方式": "按行号（同日可跨折）", "特征集": fname,
            "时间折AUC均值": float(np.mean(r["fold_auc"])),
            "时间折AUC_SD": safe_std(r["fold_auc"]),
            "pooled_time_OOF_AUC": auc(y[r["mask"]], r["oof"][r["mask"]]),
            "测试场数": int(r["mask"].sum())})

    print("\n[run ] 敏感性 4/4：固定正则强度（L2，无内层调参）")
    FIXED_ROWS = []
    for C in FIXED_C_VALUES:
        for fname, cols in FEATURE_SETS:
            r = time_cv_fixed(G[cols].to_numpy(float), y, FOLDS, C)
            FIXED_ROWS.append({"C": C, "特征集": fname,
                               "时间折AUC均值": float(np.mean(r["fold_auc"])),
                               "时间折AUC_SD": safe_std(r["fold_auc"]),
                               "pooled_time_OOF_AUC": auc(y[r["mask"]], r["oof"][r["mask"]]),
                               "测试场数": int(r["mask"].sum())})
    FIXED_C = pd.DataFrame(FIXED_ROWS)
    print(FIXED_C.pivot(index="特征集", columns="C", values="时间折AUC均值")
          .reindex(FS_NAMES).round(4).to_string())

    elapsed = time.time() - t_all
    save_cache({"key": KEY, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": round(elapsed, 1), "main": MAIN_RES,
                "sens_history": pd.DataFrame(SENS_HISTORY_ROWS),
                "sens_time": pd.DataFrame(SENS_TIME_ROWS),
                "fold_boundary": pd.DataFrame(FOLD_BOUNDARY_ROWS),
                "fixed_c": FIXED_C,
                "n_convergence_warn": N_WARN[0]})
    SENS_HISTORY = pd.DataFrame(SENS_HISTORY_ROWS)
    SENS_TIME = pd.DataFrame(SENS_TIME_ROWS)
    FOLD_BOUNDARY = pd.DataFrame(FOLD_BOUNDARY_ROWS)
    print(f"\n[总耗时] {elapsed:.1f}s | 已写入缓存 {CACHE}")
else:
    MAIN_RES = cached["main"]
    SENS_HISTORY = cached["sens_history"]
    SENS_TIME = cached["sens_time"]
    FOLD_BOUNDARY = cached["fold_boundary"]
    FIXED_C = cached["fixed_c"]
    N_WARN[0] = cached.get("n_convergence_warn", 0)
    print(f"[cache] 命中（存于 {cached['saved_at']}，当次耗时 {cached['elapsed_sec']}s）→ 跳过模型训练")
    print_cache_summary(cached)

# %% [markdown]
# ### 4.1 主结果表

# %%
def res_rows():
    rows = []
    for fname, cols in FEATURE_SETS:
        for lname in LEARNERS:
            r = MAIN_RES[lname][fname]
            fa = np.asarray(r["fold_auc"], float)
            mask = r["mask"]
            rows.append({"特征集": fname, "学习器": lname, "维度": len(cols),
                         "时间折AUC均值": float(np.mean(fa)),
                         "时间折AUC_SD": safe_std(fa),
                         "时间折AUC最小": float(np.min(fa)),
                         "时间折AUC最大": float(np.max(fa)),
                         "pooled_time_OOF_AUC": auc(y[mask], r["oof"][mask]),
                         "测试场数": int(mask.sum()),
                         "burn_in场数": int((~mask).sum())})
    return pd.DataFrame(rows)


RES = res_rows()
RES.to_csv(os.path.join(OUT, "03_prospective_auc.csv"), index=False, encoding="utf-8-sig")

piv = RES.pivot(index="特征集", columns="学习器", values="时间折AUC均值").reindex(FS_NAMES)[["L2", "XGBoost", "RF"]]
print("===== RQ2b 时间折 AUC 均值（主口径）=====")
print(piv.round(4).to_string())
print("\n===== RQ2b pooled time-OOF AUC（补充口径）=====")
print(RES.pivot(index="特征集", columns="学习器", values="pooled_time_OOF_AUC")
      .reindex(FS_NAMES)[["L2", "XGBoost", "RF"]].round(4).to_string())
print("\n—— L2 明细 ——")
print(RES[RES.学习器 == "L2"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

l2 = RES[RES.学习器 == MAIN].set_index("特征集")
d_pred = float(l2.loc["S+A+B_lag", "时间折AUC均值"] - l2.loc["S", "时间折AUC均值"])
print(f"\n★ RQ2b 关键读数（L2）：S+A+B_lag − S = {d_pred:+.4f}（时间折均值）")
print("  这是可与「赛前预测」对应的战术增量；RQ2a 的同场增量不能替代这个口径。")

# 逐折长表
rows04 = []
for fi, f in enumerate(FOLDS, start=1):
    for fname, _ in FEATURE_SETS:
        for lname in LEARNERS:
            rows04.append({"折": fi,
                           "训练开始": f"{G.date.iloc[f['train']].min():%Y-%m-%d}",
                           "训练结束": f"{G.date.iloc[f['train']].max():%Y-%m-%d}",
                           "测试开始": f"{f['test_start']:%Y-%m-%d}",
                           "测试结束": f"{f['test_end']:%Y-%m-%d}",
                           "训练场数": len(f["train"]), "测试场数": len(f["test"]),
                           "测试主胜率": float(y[f["test"]].mean()),
                           "学习器": lname, "特征集": fname,
                           "AUC": float(MAIN_RES[lname][fname]["fold_auc"][fi - 1])})
TIME_FOLD_AUC = pd.DataFrame(rows04)
TIME_FOLD_AUC.to_csv(os.path.join(OUT, "04_time_fold_auc.csv"), index=False, encoding="utf-8-sig")

# 逐折胜负（树模型 vs L2，配对）
rows05 = []
for fname, _ in FEATURE_SETS:
    l2f = np.asarray(MAIN_RES["L2"][fname]["fold_auc"], float)
    for lname in ("XGBoost", "RF"):
        mf = np.asarray(MAIN_RES[lname][fname]["fold_auc"], float)
        rows05.append({"特征集": fname, "对比": f"{lname} vs L2",
                       f"{TIME_SPLITS}折中赢L2": int((mf > l2f).sum()),
                       "平": int((mf == l2f).sum()), "输L2": int((mf < l2f).sum()),
                       "时间折平均AUC差": float((mf - l2f).mean())})
WINS = pd.DataFrame(rows05)
WINS.to_csv(os.path.join(OUT, "05_learner_time_fold_wins.csv"), index=False, encoding="utf-8-sig")
print("\n—— 模型族对照（同一套时间折，描述性）——")
print(WINS.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
print(f"  （{TIME_SPLITS} 个时间折不是独立大样本，不作显著性声明）")

# %% [markdown]
# ### 4.2 配对 bootstrap：同一批测试场上的增量
#
# 重抽样单位是**比赛**：在每个时间折的测试窗内独立有放回抽同样多的比赛，重算该折 AUC 差后对折取平均。
# 这样 CI 与主指标（时间折均值）完全同一口径。CI 反映"固定模型、换一批同分布比赛"的不确定性，
# 不覆盖重新训练全流程的方差。

# %%
def paired_boot_foldmean(p1, p0, yy, folds, n_boot=N_BOOT, seed=BOOT_SEED):
    """对「时间折均值差」做比赛级配对 bootstrap。

    每次重抽样：在每个外层折的测试窗内独立有放回抽同样多的比赛，重算该折 AUC 差，
    再对折取平均。这样 CI 与主指标（时间折均值）完全同一口径。
    """
    p1 = np.asarray(p1); p0 = np.asarray(p0); yy = np.asarray(yy)
    orig = float(np.mean([auc(yy[f["test"]], p1[f["test"]]) - auc(yy[f["test"]], p0[f["test"]])
                          for f in folds]))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        diffs = []
        for f in folds:
            te = f["test"]
            take = rng.choice(te, size=len(te), replace=True)
            if np.unique(yy[take]).size < 2:
                continue
            diffs.append(auc(yy[take], p1[take]) - auc(yy[take], p0[take]))
        if len(diffs) == len(folds):
            boots.append(float(np.mean(diffs)))
    lo, hi = np.percentile(boots, [(100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2])
    return orig, float(lo), float(hi), int(len(boots))


pairs = [("A_lag - S", "A_lag", "S"), ("B_lag - A_lag", "B_lag", "A_lag"),
         ("S+A_lag - S", "S+A_lag", "S"), ("S+B_lag - S", "S+B_lag", "S"),
         ("S+B_lag - S+A_lag", "S+B_lag", "S+A_lag"),
         ("S+A+B_lag - S", "S+A+B_lag", "S"),
         ("S+A+B_lag - S+A_lag", "S+A+B_lag", "S+A_lag"),
         ("S+A+B_lag - S+B_lag", "S+A+B_lag", "S+B_lag")]
rows06 = []
for label, f1, f0 in pairs:
    r1, r0 = MAIN_RES[MAIN][f1], MAIN_RES[MAIN][f0]
    mask = r1["mask"] & r0["mask"]
    diff, lo, hi, nb = paired_boot_foldmean(r1["oof"], r0["oof"], y, FOLDS)
    fold1 = np.asarray(r1["fold_auc"], float); fold0 = np.asarray(r0["fold_auc"], float)
    rows06.append({"对比": label, "时间折均值差": float((fold1 - fold0).mean()),
                   "CI_2.5%": lo, "CI_97.5%": hi,
                   "时间折差SD": safe_std(fold1 - fold0),
                   "pooled_OOF差": auc(y[mask], r1["oof"][mask]) - auc(y[mask], r0["oof"][mask]),
                   "共同测试场数": int(mask.sum()), "bootstrap_n": nb})
CI_TAB = pd.DataFrame(rows06)
CI_TAB.to_csv(os.path.join(OUT, "06_paired_bootstrap_ci.csv"), index=False, encoding="utf-8-sig")
print(f"===== L2 特征集增量：配对 bootstrap {CI_LEVEL}% CI（时间折均值口径，比赛级重抽样）=====")
print(CI_TAB.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
print("注：CI 只反映固定折外预测下的比赛抽样不确定性，不包含换模型 / 重训练的方差。")

# %% [markdown]
# ## 5. 结果判读（事前判据，逐条对照）
#
# 判据在 §0 已经写死：$\Delta \ge +0.05$ 且 CI 下限 > 0，才可表述为初步赛前增量。

# %%
def judge(delta, lo):
    if delta >= DELTA_MIN and lo > 0:
        return "达到事前阈值，CI 不含 0"
    if delta > 0 and lo > 0:
        return f"方向为正且 CI 不含 0，但幅度未达 +{DELTA_MIN:.2f}"
    if delta > 0:
        return "方向为正，但 CI 含 0，不能表述为稳定增量"
    return "无正向增量"


ci = CI_TAB.set_index("对比")
verdict_rows = []
for label, note in [("S+A_lag - S", "滞后战术占比超过赛前实力基线的增量"),
                    ("S+B_lag - S", "滞后'战术×位置'超过赛前实力基线的增量"),
                    ("S+B_lag - S+A_lag", "位置结构在赛前场景是否仍优于单纯战术占比"),
                    ("S+A+B_lag - S", "完整战术集（A+B）超过赛前实力基线的增量（主线读数）"),
                    ("S+A+B_lag - S+A_lag", "在 S+A 基础上加入位置结构 B 的增量"),
                    ("S+A+B_lag - S+B_lag", "在 S+B 基础上加入战术占比 A 的增量")]:
    d = float(ci.loc[label, "时间折均值差"])
    lo = float(ci.loc[label, "CI_2.5%"]); hi = float(ci.loc[label, "CI_97.5%"])
    verdict_rows.append({"指标": label, "时间折均值差": d,
                         "CI_2.5%": lo, "CI_97.5%": hi,
                         "判据": f"Δ≥{DELTA_MIN:+.2f} 且 CI 下限>0",
                         "判定": judge(d, lo), "说明": note})
verdict_rows.append({"指标": "S 的时间折AUC", "时间折均值差": float(l2.loc["S", "时间折AUC均值"]),
                     "CI_2.5%": np.nan, "CI_97.5%": np.nan, "判据": "基准",
                     "判定": "赛前实力基线", "说明": "所有增量的分母"})
verdict_rows.append({"指标": "S 的 pooled time-OOF AUC", "时间折均值差": float(l2.loc["S", "pooled_time_OOF_AUC"]),
                     "CI_2.5%": np.nan, "CI_97.5%": np.nan, "判据": "基准",
                     "判定": "补充口径", "说明": "与时间折均值并用"})
VERDICT = pd.DataFrame(verdict_rows)
VERDICT.to_csv(os.path.join(OUT, "14_verdict.csv"), index=False, encoding="utf-8-sig")
print(VERDICT.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

# %% [markdown]
# ## 6. 敏感性
#
# 三个问题：特征构造会不会改变结论、时间设计会不会改变结论、负增量是不是调参造成的。统一报 \(\Delta=S(\text{特征集})-S\)，不报 AUC 水平；不同变体的测试集/折数不同，AUC 水平不可横向比。
#
# | 组 | 变体 | 回答的问题 |
# |---|---|---|
# | 特征构造 | 收缩强度 k 1/3/5/10；历史窗口 全部/10/20 | 早期样本的收缩、战术漂移是否左右结论 |
# | 时间设计 | burn-in 30/40/50%；折数 4/5/6；折边界 日期块/行号 | 训练窗起点、折粒度、同日信息是否左右结论 |
# | 正则强度 | 内层调参 / 固定 C=0.002 / 0.02 | 负增量是不是调参造成的 |

# %%
# 统一敏感性表：全部相对同一变体下的 S，报 Δ，不报 AUC 水平。
SENS_HISTORY["相对主分析差"] = SENS_HISTORY["时间折AUC均值"] - SENS_HISTORY["特征集"].map(
    l2["时间折AUC均值"])
SENS_HISTORY.to_csv(os.path.join(OUT, "10_sensitivity_history.csv"), index=False, encoding="utf-8-sig")

SENS_TIME["相对主分析差"] = SENS_TIME["时间折AUC均值"] - SENS_TIME["特征集"].map(
    l2["时间折AUC均值"])
SENS_TIME.to_csv(os.path.join(OUT, "11_sensitivity_time_design.csv"), index=False, encoding="utf-8-sig")

FOLD_BOUNDARY["相对主分析差"] = FOLD_BOUNDARY["时间折AUC均值"] - FOLD_BOUNDARY["特征集"].map(
    l2["时间折AUC均值"])
FOLD_BOUNDARY.to_csv(os.path.join(OUT, "12_fold_boundary_comparison.csv"), index=False, encoding="utf-8-sig")

FIXED_C["相对主分析差"] = FIXED_C["时间折AUC均值"] - FIXED_C["特征集"].map(l2["时间折AUC均值"])
FIXED_C.to_csv(os.path.join(OUT, "11b_fixed_penalty.csv"), index=False, encoding="utf-8-sig")


def _delta_block(df, index_cols, group):
    """把一块敏感性结果压成 Δ(S+A−S)、Δ(S+B−S)；缺 S 时用主分析的 S。"""
    p = df.pivot_table(index=index_cols, columns="特征集", values="时间折AUC均值", sort=False)
    if "S" not in p.columns:
        p = p.assign(S=float(l2.loc["S", "时间折AUC均值"]))
    variants = [" / ".join(map(str, k if isinstance(k, tuple) else (k,))) for k in p.index]
    return pd.DataFrame({"组": group, "变体": variants,
                         "Δ(S+A_lag − S)": (p["S+A_lag"] - p["S"]).to_numpy(),
                         "Δ(S+B_lag − S)": (p["S+B_lag"] - p["S"]).to_numpy()})


MAIN_ROW = pd.DataFrame([{
    "组": "主分析", "变体": "40% / 5 折 / 日期块 / 内层调参",
    "Δ(S+A_lag − S)": float(l2.loc["S+A_lag", "时间折AUC均值"] - l2.loc["S", "时间折AUC均值"]),
    "Δ(S+B_lag − S)": float(l2.loc["S+B_lag", "时间折AUC均值"] - l2.loc["S", "时间折AUC均值"]),
}])

SENS_HISTORY["变体"] = SENS_HISTORY.apply(
    lambda r: (f"k={float(r['取值']):g}" if r["敏感维度"] == "收缩强度 k"
               else f"近 {int(float(r['取值']))} 场"), axis=1)
SENS_TIME["变体"] = SENS_TIME.apply(
    lambda r: f"burn-in {r['burn_in比例']:.0%} / {int(r['时间折数'])} 折", axis=1)
FIXED_C["变体"] = FIXED_C["C"].map(lambda c: f"固定 C={c:g}")

SENS_ALL = pd.concat([
    MAIN_ROW,
    _delta_block(SENS_HISTORY, ["变体"], "特征构造"),
    _delta_block(SENS_TIME, ["变体"], "时间设计"),
    _delta_block(FOLD_BOUNDARY, ["切分方式"], "折边界"),
    _delta_block(FIXED_C, ["变体"], "正则强度"),
], ignore_index=True)
SENS_ALL.to_csv(os.path.join(OUT, "10b_sensitivity_delta.csv"), index=False, encoding="utf-8-sig")

print("===== 敏感性：统一报 Δ（相对同一变体下的 S）=====")
print(SENS_ALL.round(4).to_string(index=False))
print("\n===== 分组汇总（min / max）=====")
_g = SENS_ALL[SENS_ALL["组"] != "主分析"].groupby("组")[["Δ(S+A_lag − S)", "Δ(S+B_lag − S)"]]
_sum = pd.concat([_g.min().add_prefix("min "), _g.max().add_prefix("max ")], axis=1)
print(_sum.round(4).to_string())

# %% [markdown]
# ## 7. 校准
#
# AUC 只看排序。赛前预测若要用于实际决策，还要看概率是否可信：把 pooled time-OOF 概率按五等分，
# 比较每档的**预测概率均值**与**实际主胜率**。

# %%
CAL_SETS = ["S", "S+A_lag", "S+B_lag", "S+A+B_lag"]
rows13 = []
for fname in CAL_SETS:
    r = MAIN_RES[MAIN][fname]
    pr = r["oof"][r["mask"]]
    yy = y[r["mask"]]
    q = pd.qcut(pr, 5, labels=False, duplicates="drop")
    for k in range(int(q.max()) + 1):
        sel = q == k
        rows13.append({"特征集": fname, "档位": f"Q{k + 1}",
                       "预测概率均值": float(pr[sel].mean()),
                       "实际主胜率": float(yy[sel].mean()),
                       "场次": int(sel.sum()),
                       "Brier_同一特征集": float(np.mean((pr - yy) ** 2)),
                       "pooled_AUC_同一特征集": auc(yy, pr)})
CAL = pd.DataFrame(rows13)
CAL.to_csv(os.path.join(OUT, "13_calibration.csv"), index=False, encoding="utf-8-sig")
print("===== pooled time-OOF 校准（五等分）=====")
print(CAL[CAL.特征集 == "S+B_lag"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nBrier：" + " | ".join(
    f"{f} {float(np.mean((MAIN_RES[MAIN][f]['oof'][MAIN_RES[MAIN][f]['mask']] - y[MAIN_RES[MAIN][f]['mask']]) ** 2)):.3f}"
    for f in CAL_SETS))

# %% [markdown]
# ## 8. 落盘
#
# | 文件 | 内容 |
# |---|---|
# | `00_design_matrix_lag.csv` | 401 行；只有赛前可得列 + 结果列 |
# | `01_lag_audit.csv` | 泄漏审计（暴力重算、日期边界、对照口径） |
# | `02_time_folds.csv` | 5 个时间折的训练/测试日期与场数 |
# | `03_prospective_auc.csv` | 特征集 × 学习器的时间折 AUC |
# | `04_time_fold_auc.csv` | 逐折长表（画折线用） |
# | `05_learner_time_fold_wins.csv` | 树模型 vs L2 的逐折胜负 |
# | `06_paired_bootstrap_ci.csv` | 增量与配对 CI |
# | `07_hyperparameters.csv` | 每折选中的超参 |
# | `08_time_oof_predictions.csv` | 时间 OOF 概率（画 ROC / 校准用） |
# | `09_rq2a_anchor.csv` | RQ2a 同场口径的对照读数（来源已标注） |
# | `10–12` | 三个敏感性表（原始 AUC 值） |
# | `10b_sensitivity_delta.csv` | 统一的 Δ 敏感性表（相对同一变体下的 S） |
# | `11b_fixed_penalty.csv` | 固定正则强度对照（排除调参假象） |
# | `13_calibration.csv` | 校准分档 |
# | `14_verdict.csv` | 事前判据逐条判定 |
# | `15_cv_results_cache.pkl` | CV 结果缓存 |
# | `16_environment_lock.txt` / `17_run_manifest.json` | 环境与运行清单 |

# %%
rows07 = []
for fi, f in enumerate(FOLDS, start=1):
    for lname in LEARNERS:
        for fname, _ in FEATURE_SETS:
            p = MAIN_RES[lname][fname]["picks"][fi - 1]
            for k, v in p.items():
                rows07.append({"折": fi, "训练开始": f"{G.date.iloc[f['train']].min():%Y-%m-%d}",
                               "训练结束": f"{G.date.iloc[f['train']].max():%Y-%m-%d}",
                               "学习器": lname, "特征集": fname, "参数": k, "取值": v})
pd.DataFrame(rows07).to_csv(os.path.join(OUT, "07_hyperparameters.csv"), index=False, encoding="utf-8-sig")

pred = pd.DataFrame({"game_id": G.game_id, "date": G.date, "y": G.y.astype(int),
                     "home_margin": G.home_margin, "time_fold": 0})
for f in FOLDS:
    pred.loc[f["test"], "time_fold"] = f["fold"]
for lname in LEARNERS:
    for fname, _ in FEATURE_SETS:
        pred[f"time_oof_{lname}_{fname}"] = MAIN_RES[lname][fname]["oof"]
pred.to_csv(os.path.join(OUT, "08_time_oof_predictions.csv"), index=False, encoding="utf-8-sig")

if os.path.exists(ANCHOR):
    anc = pd.read_csv(ANCHOR)
    anc["口径"] = "RQ2a 同场特征 · 集成 OOF（补充口径，非 per-repeat 主指标）"
    anc["来源"] = "监督基线/01_baseline_auc.csv"
    anc.to_csv(os.path.join(OUT, "09_rq2a_anchor.csv"), index=False, encoding="utf-8-sig")
    print(f"[anchor] 已复制 RQ2a 对照读数：{anc.shape[0]} 个特征集")
else:
    print(f"[anchor] 未找到 {ANCHOR}，跳过 09_rq2a_anchor.csv")

packages = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "matplotlib"]
lines = [f"python=={platform.python_version()}"]
for p in packages:
    try:
        lines.append(f"{p}=={pkg_version(p)}")
    except PackageNotFoundError:
        lines.append(f"# {p}: not installed in this environment")
with open(os.path.join(OUT, "16_environment_lock.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

manifest = {"cache_key": KEY, "data_hash": DATA_HASH,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "env": env_fingerprint(),
            "feature_sets": FEATURE_SETS,
            "cv": {"outer_splits": TIME_SPLITS, "initial_frac": TIME_INITIAL_FRAC,
                   "inner_splits": INNER_SPLITS, "lag_prior_k": LAG_PRIOR_K,
                   "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                   "fold_boundary": "date-block", "burn_in_games": len(FOLDS[0]["train"])},
            "n_convergence_warn": int(N_WARN[0]),
            "test_games": int(FOLD_TAB["测试场数"].sum()),
            "experiment_date": f"{G.date.min():%Y-%m-%d}..{G.date.max():%Y-%m-%d}"}
with open(os.path.join(OUT, "17_run_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)

print("[write] 00_design_matrix_lag / 01_lag_audit / 02_time_folds / 03_prospective_auc /")
print("        04_time_fold_auc / 05_learner_time_fold_wins / 06_paired_bootstrap_ci /")
print("        07_hyperparameters / 08_time_oof_predictions / 09_rq2a_anchor /")
print("        10_sensitivity_history / 11_sensitivity_time_design / 11b_fixed_penalty /")
print("        12_fold_boundary_comparison / 13_calibration / 14_verdict /")
print("        10b_sensitivity_delta /")
print("        16_environment_lock.txt / 17_run_manifest.json")

# -*- coding: utf-8 -*-
# 本文件由 scripts/export_snapshot.py 从 notebook 导出，**不要直接编辑**。
# 运行顺序：先跑 pipeline.py（生成 CSV），再跑本文件（生成 PNG/PDF/SVG）。
