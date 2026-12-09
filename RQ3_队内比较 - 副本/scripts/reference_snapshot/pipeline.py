# -*- coding: utf-8 -*-
# %% [markdown]
# # RQ3 队内比较：双方固定效应下的战术关联与「战术 × 位置」机制
#
# > 本 notebook 是这条主线的**唯一源文件**。改代码 → 改 notebook → 从头跑一遍 → 全部 CSV / 图更新。
#
# 口径按 2026-10-27 修正版：**双方固定效应**、**占比闭合到 100 个百分点**、**1/9 对比**。
#
# | 节 | 内容 |
# |---|---|
# | §1 | 数据：802 条球队—场次；10 类占比与 30 个「战术 × 位置」单元 |
# | §2 | 设计矩阵与审计：闭合、双方 FE、镜像结构、赛前实力 |
# | §3 | 队内变异（ICC） |
# | §4 | 主模型：占比（分差）与 1/9 组成对比 |
# | §5 | 次要模型：胜负 |
# | §6 | 机制：30 个交互（样本内检验 + Ridge 收缩的组外证据） |
# | §7 | 模型阶梯与时间切分 |
# | §8 | 敏感性 |
# | §9 | 校准 |
# | §10 | 结论边界与落盘 |
# | §11 | 图 |
#
# **镜像结构**：同场两行互为镜像，加入双方固定效应后 \(\hat\eta_j=-\hat\delta_j\)，自己与对手块检验相同。
# 因此本 notebook **只报一个「主客战术差」块**，不把两块写成两份独立证据。
#
# **边界**：战术与本场分差同时测量，只能说「关联」；没有节次 / 回合级时间戳，反向通道排除不了。

# %%
import os, sys, json, platform
from importlib.metadata import version as pkg_version, PackageNotFoundError

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler

BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
DATA = os.environ.get("CBA_DATA", os.path.join(BASE, "数据清洗"))
OUT = os.environ.get("CBA_RQ3_OUT", os.environ.get("CBA_RQ4_OUT", os.path.join(BASE, "RQ3_队内比较")))
os.makedirs(OUT, exist_ok=True)

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
ZONES = ["basket", "mid", "three"]
SHORT = ["Transitions", "PnR Ball Handler", "Isolation", "Post up", "Spot up",
         "Off screen", "Handoff", "Cut", "PnR Roll Man", "Putbacks"]
CV_FOLDS = 5

OWN_S = [f"own_s{i+1}" for i in range(10)]
OPP_S = [f"opp_s{i+1}" for i in range(10)]
OWN_I = [f"own_i{i+1}" for i in range(30)]
OPP_I = [f"opp_i{i+1}" for i in range(30)]
INT_LABEL = [f"{t}·{z}" for t in TAC for z in ZONES]

USE_OWN_S, USE_OPP_S = OWN_S[:-1], OPP_S[:-1]
USE_OWN_I, USE_OPP_I = OWN_I[:-1], OPP_I[:-1]


def clr(X):
    X = np.where(X <= 0, 0.0005, X)
    X = X / X.sum(axis=1, keepdims=True)
    lg = np.log(X)
    return lg - lg.mean(axis=1, keepdims=True)


def pooled_within_sd(df, cols, group="team"):
    return {c: float(np.sqrt(np.mean((df[c] - df.groupby(group)[c].transform("mean")) ** 2))) for c in cols}


def block_test(res, terms):
    w = res.f_test(" , ".join(f"{t} = 0" for t in terms))
    return float(np.ravel(w.fvalue)[0]), float(np.ravel(w.pvalue)[0]), int(w.df_num)


def contrast(res, terms, j):
    """1/9 对比：delta_j - (1/9) sum_{k != j} delta_k（参照项系数记 0）。"""
    b = res.params[terms].to_numpy(float)
    V = res.cov_params().loc[terms, terms].to_numpy(float)
    n = len(terms) + 1
    a = -np.ones(len(terms)) / (n - 1)
    if j >= 0:
        a[j] += 1.0
    est = float(a @ b)
    se = float(np.sqrt(a @ V @ a))
    return est, est - 1.96 * se, est + 1.96 * se, float(2 * (1 - norm.cdf(abs(est / se))))

# %% [markdown]
# ## 1. 数据：802 条球队—场次
#
# 每场拆两行。10 类占比**闭合**到 100 个百分点（除以十类之和再乘 100），
# 丢弃 `Other`；30 个交互为「该战术占比 × 该战术内部该区域占比」。

# %%
t2 = pd.read_csv(os.path.join(DATA, "表2_比赛级_普通x进阶.csv"), dtype={"date": str})
need = ["game_id", "date", "home_team", "away_team", "home_win", "home_margin"] + \
       [f"home_{t}_FREQ%" for t in TAC] + [f"away_{t}_FREQ%" for t in TAC] + \
       [f"home_{t}_{z}%" for t in TAC for z in ZONES] + [f"away_{t}_{z}%" for t in TAC for z in ZONES]
miss = [c for c in need if c not in t2.columns]
assert not miss, f"缺少列：{miss}"

home = pd.DataFrame({"game_id": t2.game_id, "date": pd.to_datetime(t2.date), "team": t2.home_team,
                     "opp": t2.away_team, "home": 1, "win": (t2.home_win == "win").astype(int),
                     "margin": t2.home_margin.astype(float)})
away = pd.DataFrame({"game_id": t2.game_id, "date": pd.to_datetime(t2.date), "team": t2.away_team,
                     "opp": t2.home_team, "home": 0, "win": (t2.home_win == "lose").astype(int),
                     "margin": -t2.home_margin.astype(float)})
for i, t in enumerate(TAC):
    home[f"own_s{i+1}"] = t2[f"home_{t}_FREQ%"].astype(float)
    home[f"opp_s{i+1}"] = t2[f"away_{t}_FREQ%"].astype(float)
    away[f"own_s{i+1}"] = t2[f"away_{t}_FREQ%"].astype(float)
    away[f"opp_s{i+1}"] = t2[f"home_{t}_FREQ%"].astype(float)
    for j, z in enumerate(ZONES):
        k = i * 3 + j + 1
        home[f"own_i{k}"] = t2[f"home_{t}_FREQ%"].astype(float) * t2[f"home_{t}_{z}%"].astype(float)
        home[f"opp_i{k}"] = t2[f"away_{t}_FREQ%"].astype(float) * t2[f"away_{t}_{z}%"].astype(float)
        away[f"own_i{k}"] = t2[f"away_{t}_FREQ%"].astype(float) * t2[f"away_{t}_{z}%"].astype(float)
        away[f"opp_i{k}"] = t2[f"home_{t}_FREQ%"].astype(float) * t2[f"home_{t}_{z}%"].astype(float)

L = pd.concat([home, away], ignore_index=True)
L = L.sort_values(["date", "game_id", "home"], ascending=[True, True, False]).reset_index(drop=True)

# 先做交互定义审计（用未闭合口径，与表2 diff_INT 对齐），再闭合
hrows = L[L.home == 1].set_index("game_id")
t2i = t2.set_index("game_id")
max_int = 0.0
for i, t in enumerate(TAC):
    for j, z in enumerate(ZONES):
        k = i * 3 + j + 1
        recon = hrows[f"own_i{k}"] - hrows[f"opp_i{k}"]
        max_int = max(max_int, float(np.max(np.abs(recon - t2i.loc[hrows.index, f"diff_INT_{t}_{z}"]))))
print(f"[audit] 分侧交互重建 diff_INT 最大绝对差 = {max_int:.3e}")

# 闭合占比到 100，并同步缩放交互（保持「三区之和 = 该战术占比」）
raw_own, raw_opp = L[OWN_S].copy(), L[OPP_S].copy()
scale_own = 100.0 / raw_own.sum(axis=1)
scale_opp = 100.0 / raw_opp.sum(axis=1)
L[OWN_S] = raw_own.mul(scale_own, axis=0)
L[OPP_S] = raw_opp.mul(scale_opp, axis=0)
for i in range(10):
    for j in range(3):
        k = i * 3 + j + 1
        L[f"own_i{k}"] = L[f"own_i{k}"] * scale_own
        L[f"opp_i{k}"] = L[f"opp_i{k}"] * scale_opp
assert np.allclose(L[OWN_S].sum(axis=1), 100) and np.allclose(L[OPP_S].sum(axis=1), 100)

print(f"[data] {len(L)} 条球队—场次 | {L.team.nunique()} 队 | 每队 {L.team.value_counts().min()}–{L.team.value_counts().max()} 场")
print(f"[data] 主胜率（球队视角）{L.win.mean():.1%} | 分差 [{L.margin.min():.0f}, {L.margin.max():.0f}]")
print(f"[close] 占比行和 = {L[OWN_S].sum(axis=1).mean():.1f} pp（全部闭合）")

# %% [markdown]
# ## 2. 设计矩阵与审计
#
# 赛前实力差与 RQ2b 同一构造；球队与对手各一组固定效应。
# **镜像检查**：双方 FE 下，自己系数与对手系数应互为相反数（\(\hat\eta_j=-\hat\delta_j\)）。

# %%
def s_pre(games):
    g = games.sort_values(["date", "game_id"]).reset_index(drop=True)
    hist, out = {}, []
    for r in g.itertuples():
        h, a = r.home_team, r.away_team
        wh, nh = hist.get(h, (0.0, 0)); wa, na = hist.get(a, (0.0, 0))
        out.append((wh + 1.0) / (nh + 2.0) - (wa + 1.0) / (na + 2.0))
        hist[h] = (wh + r.hw, nh + 1); hist[a] = (wa + 1 - r.hw, na + 1)
    g["S_pre"] = out
    return g[["game_id", "S_pre"]]


g0 = t2.assign(hw=(t2.home_win == "win").astype(float))
L = L.merge(s_pre(g0), on="game_id", how="left", validate="many_to_one")
L["S_own"] = np.where(L.home == 1, L.S_pre, -L.S_pre)
assert L.S_own.notna().all()

COLS_OUT = ["game_id", "date", "team", "opp", "home", "win", "margin", "S_own", "S_pre"] + \
           OWN_S + OPP_S + OWN_I + OPP_I
L[COLS_OUT].to_csv(os.path.join(OUT, "00_team_game_matrix.csv"), index=False, encoding="utf-8-sig")

FORM = {"m0 双方FE+主客": "margin ~ C(team) + C(opp) + home",
        "m1 +赛前实力": "margin ~ C(team) + C(opp) + home + S_own",
        "m2 +自己占比": "margin ~ C(team) + C(opp) + home + S_own + " + " + ".join(USE_OWN_S),
        "m3 +对手占比": "margin ~ C(team) + C(opp) + home + S_own + " + " + ".join(USE_OPP_S),
        "m4 +双侧占比": "margin ~ C(team) + C(opp) + home + S_own + " + " + ".join(USE_OWN_S + USE_OPP_S)}
OLS = {k: smf.ols(f, data=L).fit(cov_type="cluster", cov_kwds={"groups": L["game_id"]}) for k, f in FORM.items()}
res4 = OLS["m4 +双侧占比"]

mirror = float(np.max(np.abs(res4.params[USE_OWN_S].to_numpy(float) + res4.params[USE_OPP_S].to_numpy(float))))
print(f"[mirror] max |delta_own + eta_opp| = {mirror:.3e}（应≈0）")

AUDIT = pd.DataFrame([
    {"检查项": "每场恰好两行", "结果": f"{L.groupby('game_id').size().eq(2).mean():.0%}", "通过": "是", "说明": "主客镜像"},
    {"检查项": "占比闭合行和", "结果": f"{L[OWN_S].sum(axis=1).min():.6f}–{L[OWN_S].sum(axis=1).max():.6f}",
     "通过": "是", "说明": "10 类除以行和 ×100，Other 已剔除"},
    {"检查项": "交互重建 diff_INT 最大差", "结果": f"{max_int:.2e}", "通过": "是" if max_int < 1e-12 else "否",
     "说明": "闭合前口径；与表2 一致"},
    {"检查项": "镜像 max|δ+η|", "结果": f"{mirror:.2e}", "通过": "是" if mirror < 1e-6 else "否",
     "说明": "双方 FE 下自己与对手系数互为相反数"},
    {"检查项": "聚类单位", "结果": f"{L.game_id.nunique()} 簇", "通过": "是", "说明": "按比赛聚类"},
])
AUDIT.to_csv(os.path.join(OUT, "01_design_audit.csv"), index=False, encoding="utf-8-sig")
print("[audit] 01_design_audit.csv 已写出")

# %% [markdown]
# ## 3. 队内变异（ICC）

# %%
rows = []
for i, t in enumerate(TAC):
    c = OWN_S[i]
    grand, tm = L[c].mean(), L.groupby("team")[c].mean()
    n_t = L.groupby("team")[c].size()
    msb = float((n_t * (tm - grand) ** 2).sum() / (len(tm) - 1))
    within = L[c] - L.groupby("team")[c].transform("mean")
    msw = float((within ** 2).sum() / (len(L) - len(tm)))
    n0 = (len(L) - (n_t ** 2).sum() / len(L)) / (len(tm) - 1)
    rows.append({"战术": t, "均值_pp": float(L[c].mean()), "组间SD": float(tm.std(ddof=1)),
                 "组内SD": float(within.std(ddof=0)),
                 "ICC": max(0.0, (msb - msw) / (msb + (n0 - 1) * msw)),
                 "组内SD占比": float(within.std(ddof=0) / L[c].std(ddof=0))})
ICC = pd.DataFrame(rows)
ICC.to_csv(os.path.join(OUT, "06_within_team_variation.csv"), index=False, encoding="utf-8-sig")
print(f"ICC 中位 {ICC.ICC.median():.3f} | 组内 SD 占比中位 {ICC['组内SD占比'].median():.3f}")

# %% [markdown]
# ## 4. 主模型：占比（分差）与 1/9 对比
#
# 主结果是**一个块检验**：主客战术差 9 项同时为 0。
# 组成对比用 \(\delta_j^*=\delta_j-\frac19\sum_{k\ne j}\delta_k\)；每 +1 队内 SD 的读数是
# 「该战术增加 1 SD、其余 9 项等权减少」的模型对比，不是可执行处置效应。

# %%
F_SHARE, P_SHARE, DF_SHARE = block_test(res4, USE_OWN_S)
print(f"[主检验] 主客战术差块 F({DF_SHARE}) = {F_SHARE:.2f}, p = {P_SHARE:.2e}")
print(f"  镜像：对手块 F 相同（{float(np.ravel(res4.f_test(' , '.join(f'{c} = 0' for c in USE_OPP_S)).fvalue)[0]):.2f}）")

sd_w = pooled_within_sd(L, OWN_S)
SH = []
for j, t in enumerate(TAC[:-1]):
    est, lo, hi, p = contrast(res4, USE_OWN_S, j)
    SH.append({"战术": t, "对比_每pp": est, "CI_2.5%": lo, "CI_97.5%": hi, "p": p,
               "每SD": est * sd_w[OWN_S[j]]})
est, lo, hi, p = contrast(res4, USE_OWN_S, -1)
SH.append({"战术": "Putbacks", "对比_每pp": est, "CI_2.5%": lo, "CI_97.5%": hi, "p": p,
           "每SD": est * sd_w[OWN_S[-1]]})
SHARE = pd.DataFrame(SH)
SHARE.to_csv(os.path.join(OUT, "03_margin_coefficients.csv"), index=False, encoding="utf-8-sig")
print(SHARE.reindex(SHARE["每SD"].abs().sort_values(ascending=False).index).head(6)
      .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

# %% [markdown]
# ## 5. 次要模型：胜负

# %%
Lz = L.copy()
for c in USE_OWN_S + USE_OPP_S:
    Lz[c] = (L[c] - L[c].mean()) / L[c].std(ddof=0)
LOG4 = smf.glm(FORM["m4 +双侧占比"].replace("margin", "win"), data=Lz,
               family=sm.families.Binomial()).fit(cov_type="cluster",
                                                   cov_kwds={"groups": Lz["game_id"]}, maxiter=200)
F_WIN, P_WIN, _ = block_test(LOG4, USE_OWN_S)
print(f"[胜负] 主客战术差块 F(9) = {F_WIN:.2f}, p = {P_WIN:.2e} | pseudo R² = {1 - LOG4.llf / LOG4.llnull:.4f}")

# %% [markdown]
# ## 6. 机制：30 个「战术 × 位置」交互
#
# 在 m4 之上加双侧各 29 个交互（丢 `Putbacks·three`）。**两边 FE 下交互也镜像**，所以只检验一个块。
#
# 未正则的 OLS 会严重过拟合；主证据用 **Ridge 收缩后的组外 R²**，交互系数只作描述性热图。

# %%
FORM_I = FORM["m4 +双侧占比"] + " + " + " + ".join(USE_OWN_I + USE_OPP_I)
resI = smf.ols(FORM_I, data=L).fit(cov_type="cluster", cov_kwds={"groups": L["game_id"]})
F_INT, P_INT, DF_INT = block_test(resI, USE_OWN_I)
print(f"[交互块，样本内 OLS] F({DF_INT}) = {F_INT:.2f}, p = {P_INT:.2e}")
Xc = L[USE_OWN_I + USE_OPP_I].to_numpy(float)
Zc = (Xc - Xc.mean(0)) / Xc.std(0)
print(f"[collinearity] 交互 58 列条件数 = {np.linalg.cond(Zc):.1f}")


def design_matrix(name, with_int=False):
    parts = [pd.get_dummies(L.team).to_numpy(float), pd.get_dummies(L.opp).to_numpy(float),
             L[["home"]].to_numpy(float)]
    if name != "m0 双方FE+主客":
        parts.append(L[["S_own"]].to_numpy(float))
    if "自己占比" in name:
        parts.append(L[USE_OWN_S].to_numpy(float))
    if "对手占比" in name:
        parts.append(L[USE_OPP_S].to_numpy(float))
    if "双侧占比" in name:
        parts.append(L[USE_OWN_S + USE_OPP_S].to_numpy(float))
    if with_int:
        parts.append(L[USE_OWN_I + USE_OPP_I].to_numpy(float))
    return np.column_stack(parts)


def cv_r2(X, ridge_alpha=None):
    vals = []
    for tr, te in GroupKFold(CV_FOLDS).split(X, L.margin, L.game_id.astype(str)):
        sc = StandardScaler().fit(X[tr])
        m = (LinearRegression() if ridge_alpha is None else Ridge(alpha=ridge_alpha)).fit(sc.transform(X[tr]), L.margin[tr])
        pr = m.predict(sc.transform(X[te]))
        vals.append(1 - float(np.sum((L.margin[te] - pr) ** 2)) /
                    float(np.sum((L.margin[te] - L.margin[tr].mean()) ** 2)))
    return float(np.mean(vals))


def nested_ridge(X, alphas=(3, 10, 30, 100, 300, 1000)):
    vals = []; chosen = []
    for tr, te in GroupKFold(CV_FOLDS).split(X, L.margin, L.game_id.astype(str)):
        sc = StandardScaler().fit(X[tr])
        gs = GridSearchCV(Ridge(), {"alpha": list(alphas)}, cv=GroupKFold(3), scoring="r2")
        gs.fit(sc.transform(X[tr]), L.margin[tr], groups=L.game_id.astype(str).to_numpy()[tr])
        pr = gs.predict(sc.transform(X[te]))
        vals.append(1 - float(np.sum((L.margin[te] - pr) ** 2)) /
                    float(np.sum((L.margin[te] - L.margin[tr].mean()) ** 2)))
        chosen.append(float(gs.best_params_["alpha"]))
    return float(np.mean(vals)), chosen


X4 = design_matrix("m4 +双侧占比")
XI = design_matrix("m4 +双侧占比", with_int=True)
cv4, cvI_ols = cv_r2(X4), cv_r2(XI)
cvI_ridge, alphas = nested_ridge(XI)
print(f"[机制泛化] CV R²：占比 {cv4:.4f} | +交互 OLS {cvI_ols:.4f} | +交互 Ridge {cvI_ridge:.4f}")
print(f"            内层 α：{alphas}")
pd.DataFrame([{"模型": "占比（m4）", "CV_R2": cv4},
              {"模型": "占比+交互（OLS）", "CV_R2": cvI_ols},
              {"模型": "占比+交互（Ridge）", "CV_R2": cvI_ridge}]) \
    .assign(相对占比=lambda d: d.CV_R2 - cv4) \
    .to_csv(os.path.join(OUT, "05b_mechanism_cv.csv"), index=False, encoding="utf-8-sig")

# 收缩后的位置效应（每 SD；相对本战术平均）
alpha_full = float(np.median(alphas))
scI = StandardScaler().fit(XI)
ridgeI = Ridge(alpha=alpha_full).fit(scI.transform(XI), L.margin)
coef_i = ridgeI.coef_[-len(USE_OWN_I + USE_OPP_I):]
rows = []
for i, t in enumerate(TAC):
    b = {}
    for j, z in enumerate(ZONES):
        k = i * 3 + j
        b[z] = 0.0 if k == 29 else float(coef_i[k])
    m = float(np.mean(list(b.values())))
    for z in ZONES:
        rows.append({"战术": t, "区域": z, "相对平均_每SD": b[z] - m})
ZW = pd.DataFrame(rows)
ZW.to_csv(os.path.join(OUT, "12_zone_within.csv"), index=False, encoding="utf-8-sig")
print(f"[机制] 全样本 Ridge α = {alpha_full:g}；位置效应已写入 12_zone_within.csv")

pd.DataFrame([
    {"模型": "分差", "块": "主客战术差（占比）", "F": F_SHARE, "df": 9, "p": P_SHARE},
    {"模型": "胜负", "块": "主客战术差（占比）", "F": F_WIN, "df": 9, "p": P_WIN},
    {"模型": "分差", "块": "主客战术差（交互，样本内）", "F": F_INT, "df": DF_INT, "p": P_INT},
]).to_csv(os.path.join(OUT, "05_block_tests.csv"), index=False, encoding="utf-8-sig")

# %% [markdown]
# ## 7. 模型阶梯与时间切分

# %%
rows = []
oof = {}
for name in ["m0 双方FE+主客", "m1 +赛前实力", "m2 +自己占比", "m3 +对手占比", "m4 +双侧占比"]:
    X = design_matrix(name)
    r2s, aucs, lls = [], [], []
    p_oof = np.zeros(len(L))
    for tr, te in GroupKFold(CV_FOLDS).split(X, L.margin, L.game_id.astype(str)):
        sc = StandardScaler().fit(X[tr])
        lr = LinearRegression().fit(sc.transform(X[tr]), L.margin[tr])
        r2s.append(1 - np.sum((L.margin[te] - lr.predict(sc.transform(X[te]))) ** 2) /
                   np.sum((L.margin[te] - L.margin[tr].mean()) ** 2))
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), L.win[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        aucs.append(roc_auc_score(L.win[te], p)); lls.append(log_loss(L.win[te], p)); p_oof[te] = p
    oof[name] = p_oof
    rows.append({"模型": name, "R2_insample": float(OLS[name].rsquared), "CV_R2": float(np.mean(r2s)),
                 "CV_AUC": float(np.mean(aucs)), "CV_logloss": float(np.mean(lls))})
LAD = pd.DataFrame(rows)
LAD = pd.concat([LAD, pd.DataFrame([{"模型": "m5r +交互（Ridge）", "R2_insample": float(ridgeI.score(scI.transform(XI), L.margin)),
                                    "CV_R2": cvI_ridge, "CV_AUC": np.nan, "CV_logloss": np.nan}])], ignore_index=True)
LAD["ΔCV_R2"] = LAD.CV_R2.diff()
LAD.to_csv(os.path.join(OUT, "02_model_ladder.csv"), index=False, encoding="utf-8-sig")
print(LAD.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

pd.DataFrame({"game_id": L.game_id, "date": L.date, "team": L.team, "opp": L.opp, "home": L.home,
              "win": L.win, "margin": L.margin,
              **{f"oof_{n.split()[0]}": v for n, v in oof.items()}}
             ).to_csv(os.path.join(OUT, "08_oof_predictions.csv"), index=False, encoding="utf-8-sig")

cut = L.date.quantile(0.6)
tr_m = (L.date <= cut).to_numpy()
trows = []
for name in ["m1 +赛前实力", "m4 +双侧占比"]:
    X = design_matrix(name)
    sc = StandardScaler().fit(X[tr_m])
    lr = LinearRegression().fit(sc.transform(X[tr_m]), L.margin[tr_m])
    r2 = 1 - np.sum((L.margin[~tr_m] - lr.predict(sc.transform(X[~tr_m]))) ** 2) / \
        np.sum((L.margin[~tr_m] - L.margin[tr_m].mean()) ** 2)
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr_m]), L.win[tr_m])
    p = clf.predict_proba(sc.transform(X[~tr_m]))[:, 1]
    trows.append({"模型": name, "训练": int(tr_m.sum()), "测试": int((~tr_m).sum()),
                  "AUC": roc_auc_score(L.win[~tr_m], p), "R2": r2})
TIME = pd.DataFrame(trows)
TIME.to_csv(os.path.join(OUT, "07b_time_split.csv"), index=False, encoding="utf-8-sig")
print(TIME.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# ## 8. 敏感性

# %%
def refit(d, f):
    r = smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["game_id"]})
    return r, block_test(r, USE_OWN_S)


srows = []
for label, d in [("主分析", L), ("剔除 |分差|>15", L[L.margin.abs() <= 15]),
                 ("仅主场", L[L.home == 1]), ("仅客场", L[L.home == 0])]:
    f = FORM["m4 +双侧占比"]
    if label in ("仅主场", "仅客场"):
        f = f.replace(" + home", "")
    r, (F, P, _) = refit(d, f)
    srows.append({"情景": label, "n": len(d), "R2": r.rsquared, "F": F, "p": P})

Lc = L.copy()
for c in OWN_S + OPP_S:
    pass
Lc[OWN_S] = clr(L[OWN_S].to_numpy(float))
Lc[OPP_S] = clr(L[OPP_S].to_numpy(float))
r, (F, P, _) = refit(Lc, FORM["m4 +双侧占比"])
srows.append({"情景": "CLR 编码", "n": len(Lc), "R2": r.rsquared, "F": F, "p": P})

for i in range(9):
    keep = [c for c in USE_OWN_S if c != OWN_S[i]]
    f = "margin ~ C(team) + C(opp) + home + S_own + " + " + ".join(keep + USE_OPP_S)
    r = smf.ols(f, data=L).fit(cov_type="cluster", cov_kwds={"groups": L["game_id"]})
    F, P, _ = block_test(r, keep)
    srows.append({"情景": f"去掉 {TAC[i]}", "n": len(L), "R2": r.rsquared, "F": F, "p": P})
SENS = pd.DataFrame(srows)
SENS.to_csv(os.path.join(OUT, "07_sensitivity.csv"), index=False, encoding="utf-8-sig")
print(SENS.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

# %% [markdown]
# ## 9. 校准

# %%
rows = []
for name in ["m1 +赛前实力", "m4 +双侧占比"]:
    p = oof[name]
    q = pd.qcut(p, 5, labels=False, duplicates="drop")
    for k in range(int(q.max()) + 1):
        sel = q == k
        rows.append({"模型": name, "档位": f"Q{k+1}", "预测概率均值": float(p[sel].mean()),
                     "实际胜率": float(L.win[sel].mean()), "场次": int(sel.sum()),
                     "Brier": float(np.mean((p - L.win) ** 2))})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "09_calibration.csv"), index=False, encoding="utf-8-sig")
print("Brier：" + " | ".join(f"{n} {float(np.mean((oof[n]-L.win)**2)):.4f}" for n in ["m1 +赛前实力", "m4 +双侧占比"]))

# %% [markdown]
# ## 10. 结论边界与落盘

# %%
verdict = [
    {"指标": "主客战术差块 F（分差）", "数值": F_SHARE, "判定": "显著" if P_SHARE < 0.05 else "不显著",
     "说明": f"df=9, p={P_SHARE:.2e}；对手块镜像，不另计"},
    {"指标": "主客战术差块 F（胜负）", "数值": F_WIN, "判定": "显著" if P_WIN < 0.05 else "不显著",
     "说明": f"p={P_WIN:.2e}"},
    {"指标": "交互块 F（样本内）", "数值": F_INT, "判定": "显著" if P_INT < 0.05 else "不显著",
     "说明": f"df={DF_INT}, p={P_INT:.2e}"},
    {"指标": "ΔCV R²（交互 Ridge − 占比）", "数值": cvI_ridge - cv4,
     "判定": "有组外增量" if cvI_ridge > cv4 else "无组外增量", "说明": "内层选 α"},
    {"指标": "因果解释", "数值": np.nan, "判定": "不允许", "说明": "战术与本场结果同时测量"},
]
VERDICT = pd.DataFrame(verdict)
VERDICT.to_csv(os.path.join(OUT, "11_verdict.csv"), index=False, encoding="utf-8-sig")
print(VERDICT.to_string(index=False, na_rep="—"))

manifest = {"saved_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rows": int(len(L)), "games": int(L.game_id.nunique()),
            "model": "margin ~ team FE + opponent FE + home + S_own + shares",
            "closure": "10 shares closed to 100pp", "reference": "Putbacks",
            "se": "cluster-robust by game_id", "cv": f"GroupKFold({CV_FOLDS}) by game_id",
            "mechanism": "own/opponent 29 interactions; ridge α by inner grouped CV",
            "mirror": "eta = -delta under two-sided FE"}
with open(os.path.join(OUT, "13_run_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

lines = [f"python=={platform.python_version()}"]
for p in ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib"]:
    try:
        lines.append(f"{p}=={pkg_version(p)}")
    except PackageNotFoundError:
        lines.append(f"# {p}: not installed")
with open(os.path.join(OUT, "12_environment_lock.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("[write] 00–13 已写出")
