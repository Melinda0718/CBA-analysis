# -*- coding: utf-8 -*-
"""RQ3 迁移检验（full model：A + 战术×位置 mix + 实力 + 主客 + 球队效应）。

前半季→后半季 / 留队法 / 逐月外推，输出（只产数据，不画图）
  40_transfer_metrics.csv   各切分的 R² / RMSE / 95% 覆盖率 / 符号一致率
  41_coef_drift.csv         9 个 δ* 的 前半季 / 后半季 估计与区间
  42_transfer_pred.csv      后半季逐场的观测 / 预测 / 区间
  43_mix_drift.csv          20 个 ζ 的两半估计与区间

图 4–7 全部由 CBA_RQ3_队内比较.ipynb 的 §9 读取这些 CSV 时生成，
避免脚本与 notebook 互相覆盖同一批 PNG。
"""
import os

import numpy as np
import pandas as pd

BASE = r"C:\Users\gyz20\Desktop\CBA\RQ3_队内比较"
C_POS, C_NEG, C_NS = "#C12E34", "#005EAA", "#1F2933"
INK, MUTE = "#1F2933", "#6B7280"

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
EN = {"Transitions": "Transitions", "Pick & Roll Ball Handler": "PnR Ball Handler",
      "Isolation": "Isolation", "Post up": "Post Up", "Spot up": "Spot Up",
      "Off screen": "Off Screen", "Handoff": "Handoff", "Cut": "Cut",
      "Pick & Roll Roll Man": "PnR Roll Man", "Putbacks": "Putbacks"}
OWN = [f"own_s{i+1}" for i in range(10)]
OPP = [f"opp_s{i+1}" for i in range(10)]
ZONES = ["basket", "mid", "three"]

df = pd.read_csv(os.path.join(BASE, "00_team_game_matrix.csv"), encoding="utf-8-sig")
df = df.sort_values(["date", "game_id"]).reset_index(drop=True)
MIX_IDX = list(range(21, 41))


def design(train_mask):
    tm = train_mask.to_numpy()
    tr = df[tm]

    # --- A：队内/队间分解（SD 与队均值只用训练集）
    team_mean = tr.groupby("team")[OWN].mean()
    sd = {}
    for c in OWN:
        resid = tr[c].to_numpy() - tr["team"].map(team_mean[c]).to_numpy()
        sd[c] = max(float(np.sqrt(np.mean(resid ** 2))), 1e-6)
    D = np.column_stack([(df[o].to_numpy() - df[p].to_numpy()) / sd[o]
                         for o, p in zip(OWN, OPP)])[:, :9]
    tmA = pd.DataFrame(D[tm]).groupby(df.loc[tm, "team"].to_numpy()).mean()
    D_b = np.vstack([tmA.loc[t].to_numpy() if t in tmA.index else np.zeros(9) for t in df["team"]])
    D_w = D - D_b

    # --- B：战术内 mix（篮下/中距，三分作参照）
    own_mix = np.column_stack([df[f"own_i{i*3+z+1}"] / df[OWN[i]].clip(lower=1e-6)
                               for i in range(10) for z in range(3)])
    opp_mix = np.column_stack([df[f"opp_i{i*3+z+1}"] / df[OPP[i]].clip(lower=1e-6)
                               for i in range(10) for z in range(3)])
    Dm = (own_mix - opp_mix)[:, [j for j in range(30) if j % 3 != 2]]
    tabB = pd.DataFrame(Dm[tm])
    meanB_team = tabB.groupby(df.loc[tm, "team"].to_numpy()).mean()
    meanB = np.vstack([meanB_team.loc[t].to_numpy() if t in meanB_team.index else np.zeros(20)
                       for t in df["team"]])
    sdB = np.sqrt(np.mean((Dm[tm] - meanB[tm]) ** 2, axis=0))
    sdB[sdB <= 0] = 1.0
    Wmix = (Dm - meanB) / sdB

    s_mean, s_sd = float(df.loc[tm, "S_own"].mean()), float(df.loc[tm, "S_own"].std(ddof=0))
    S = (df["S_own"].to_numpy() - s_mean) / s_sd

    X = np.column_stack([np.ones(len(df)), df["home"].to_numpy(float), S, D_w, D_b, Wmix])
    teams = sorted(df["team"].unique())
    idx = {t: i for i, t in enumerate(teams)}
    Z = np.zeros((len(df), len(teams)))
    r = np.arange(len(df))
    Z[r, [idx[t] for t in df["team"]]] += 1.0
    Z[r, [idx[t] for t in df["opp"]]] -= 1.0
    return X, Z


def gibbs(X, y, Z, sd_fixed, seeds=(11, 12, 13, 14), iters=2400, burn=600, thin=2,
          a0=0.5, b0=0.5):
    n, p = X.shape
    k = Z.shape[1]
    XtX, Xty = X.T @ X, X.T @ y
    sd_fixed = np.asarray(sd_fixed, float).copy()
    out_b, out_w, out_s2 = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        beta = np.zeros(p); beta[0] = float(np.mean(y)); 
        w = np.zeros(k)
        res = y - X @ beta - Z @ w
        s2 = max(float(res @ res) / (n - p - k), 1.0)
        sw2 = 1.0
        tau2 = 1.0
        n_j = (Z * Z).sum(axis=0)
        bd, wd, s2d = [], [], []
        for it in range(iters):
            prec0 = 1.0 / sd_fixed ** 2
            prec0[MIX_IDX] = 1.0 / tau2
            V = np.linalg.inv(XtX / s2 + np.diag(prec0))
            m = V @ (Xty - X.T @ (Z @ w)) / s2
            V = (V + V.T) * 0.5
            beta = rng.multivariate_normal(m, V, check_valid="ignore")
            res = y - X @ beta - Z @ w
            for j in range(k):
                zj = Z[:, j]
                num = float(zj @ res) + w[j] * float(n_j[j])
                prec = 1.0 / sw2 + float(n_j[j]) / s2
                new = num / s2 / prec
                res -= zj * (new - w[j]); w[j] = new
            s2 = (b0 + float(res @ res) / 2.0) / rng.gamma(a0 + n / 2.0, 1.0)
            sw2 = (b0 + float(w @ w) / 2.0) / rng.gamma(a0 + k / 2.0, 1.0)
            bm = beta[MIX_IDX]
            tau2 = (b0 + float(bm @ bm) / 2.0) / rng.gamma(a0 + len(MIX_IDX) / 2.0, 1.0)
            if it >= burn and (it - burn) % thin == 0:
                bd.append(beta.copy()); wd.append(w.copy()); s2d.append(s2)
        out_b.append(np.asarray(bd)); out_w.append(np.asarray(wd)); out_s2.append(np.asarray(s2d))
    return {"beta": np.concatenate(out_b), "w": np.concatenate(out_w),
            "s2": np.concatenate(out_s2)}


def contrast(beta):
    d = np.zeros((len(beta), 10))
    d[:, :9] = beta[:, 3:12]
    return d - d.mean(axis=1, keepdims=True)


SD_FIXED = [20, 10, 5] + [2.5] * 18 + [1.0] * 20   # 后 20 项被 tau 覆盖，占位
y = df["margin"].to_numpy(float)


def evaluate(Xtr, ytr, Ztr, Xte, yte, Zte):
    f = gibbs(Xtr, ytr, Ztr, SD_FIXED)
    mu = Xte @ f["beta"].T + Zte @ f["w"].T
    yrep = mu + np.sqrt(f["s2"])[None, :] * np.random.default_rng(7).standard_normal(mu.shape)
    yhat = mu.mean(1)
    lo, hi = np.percentile(yrep, 2.5, axis=1), np.percentile(yrep, 97.5, axis=1)
    ss = float(np.sum((yte - yhat) ** 2))
    return {"fit": f, "yhat": yhat, "lo": lo, "hi": hi,
            "r2": 1.0 - ss / float(np.sum((yte - yte.mean()) ** 2)),
            "rmse": float(np.sqrt(ss / len(yte))),
            "coverage": float(np.mean((yte >= lo) & (yte <= hi)))}


rows = []

# ---------------------------------------------------------------- 1) 前半季 → 后半季
games = df.drop_duplicates("game_id").sort_values("date")["game_id"].to_numpy()
half = games[: len(games) // 2]
m_tr = df["game_id"].isin(half).to_numpy()
m_te = ~m_tr
X, Z = design(pd.Series(m_tr, index=df.index))
r_half = evaluate(X[m_tr], y[m_tr], Z[m_tr], X[m_te], y[m_te], Z[m_te])
rows.append({"切分": "前半季→后半季", "n_train": int(m_tr.sum()), "n_test": int(m_te.sum()),
             "R2": r_half["r2"], "RMSE": r_half["rmse"], "覆盖率": r_half["coverage"],
             "符号一致": np.nan})

pd.DataFrame({"观测": y[m_te], "预测": r_half["yhat"], "下限": r_half["lo"],
              "上限": r_half["hi"]}).to_csv(os.path.join(BASE, "42_transfer_pred.csv"),
                                             index=False, encoding="utf-8-sig")

f_h2 = gibbs(X[m_te], y[m_te], Z[m_te], SD_FIXED)
c1, c2 = contrast(r_half["fit"]["beta"]), contrast(f_h2["beta"])
d1, d2 = c1.mean(0), c2.mean(0)
sign_agree = float(np.mean(np.sign(d1[:9]) == np.sign(d2[:9])))

# δ* 的两半估计与区间 → 41_coef_drift.csv（全样本列取自主表，保证与图 1 同源）
q1 = np.percentile(c1, [2.5, 97.5], axis=0)
q2 = np.percentile(c2, [2.5, 97.5], axis=0)
_main = pd.read_csv(os.path.join(BASE, "20_bayes_coefficients.csv"), encoding="utf-8-sig")
_main = _main[_main["战术"] != "Putbacks"].set_index("战术")
_d0 = _main.loc[TAC[:9], "对比_每SD"].to_numpy()
pd.DataFrame({"战术": TAC[:9], "全样本": _d0,
              "前半季": d1[:9], "前半季_2.5": q1[0, :9], "前半季_97.5": q1[1, :9],
              "后半季": d2[:9], "后半季_2.5": q2[0, :9], "后半季_97.5": q2[1, :9]}
             ).to_csv(os.path.join(BASE, "41_coef_drift.csv"), index=False, encoding="utf-8-sig")
rows[0]["符号一致"] = sign_agree

z1, z2 = r_half["fit"]["beta"][:, 21:41], f_h2["beta"][:, 21:41]
zq1 = np.percentile(z1, [2.5, 97.5], axis=0)
zq2 = np.percentile(z2, [2.5, 97.5], axis=0)
zm1, zm2 = z1.mean(0), z2.mean(0)
z_sig2 = (zq2[0] > 0) | (zq2[1] < 0)
z_sig1 = (zq1[0] > 0) | (zq1[1] < 0)
z_sign = float(np.mean(np.sign(zm1) == np.sign(zm2)))
z_r = float(np.corrcoef(zm1, zm2)[0, 1])
ZONES2 = ["basket", "mid"]
mix_names = [f"{TAC[k // 2]} · {ZONES2[k % 2]}" for k in range(20)]
pd.DataFrame({"单元": mix_names,
              "前半季": zm1, "前半季_2.5": zq1[0], "前半季_97.5": zq1[1], "前半季_显著": z_sig1,
              "后半季": zm2, "后半季_2.5": zq2[0], "后半季_97.5": zq2[1], "后半季_显著": z_sig2}
             ).to_csv(os.path.join(BASE, "43_mix_drift.csv"), index=False, encoding="utf-8-sig")
print(f"mix 块：sign agreement {int(z_sign*20)}/20, r = {z_r:.2f}, "
      f"两半显著各 {int(z_sig1.sum())}/{int(z_sig2.sum())} 项")


# ---------------------------------------------------------------- 2) 留队法
teams = sorted(df["team"].unique())
rng = np.random.default_rng(2026)
for rep in range(5):
    hold = list(rng.choice(teams, 5, replace=False))
    mt = ~df["team"].isin(hold).to_numpy()
    me = ~mt
    X, Z = design(pd.Series(mt, index=df.index))
    rr = evaluate(X[mt], y[mt], Z[mt], X[me], y[me], Z[me])
    rows.append({"切分": f"留队法 #{rep+1}（5 队）", "n_train": int(mt.sum()),
                 "n_test": int(me.sum()), "R2": rr["r2"], "RMSE": rr["rmse"],
                 "覆盖率": rr["coverage"], "符号一致": np.nan})

# ---------------------------------------------------------------- 3) 逐月外推
df["month"] = df["date"].str[:7]
months = sorted(df["month"].unique())
for i in range(1, len(months)):
    mt = df["month"].isin(months[:i]).to_numpy()
    me = df["month"].eq(months[i]).to_numpy()
    if me.sum() < 40:
        continue
    # 单月训练（158 条 / 79 场）球队效应收缩过强，R² 不具可比性，按事先规则跳过
    if mt.sum() < 250:
        print(f"skip {months[i]}: n_train={int(mt.sum())} < 250")
        continue
    X, Z = design(pd.Series(mt, index=df.index))
    rr = evaluate(X[mt], y[mt], Z[mt], X[me], y[me], Z[me])
    rows.append({"切分": f"逐月：{months[i]}", "n_train": int(mt.sum()), "n_test": int(me.sum()),
                 "R2": rr["r2"], "RMSE": rr["rmse"], "覆盖率": rr["coverage"], "符号一致": np.nan})

met = pd.DataFrame(rows)
met.to_csv(os.path.join(BASE, "40_transfer_metrics.csv"), index=False, encoding="utf-8-sig")
print(met.round(3).to_string(index=False))

print("csv only: 图 4/5/6/7 由 notebook 生成")
