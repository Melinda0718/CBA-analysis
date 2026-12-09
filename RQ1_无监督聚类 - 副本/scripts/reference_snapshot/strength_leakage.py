# -*- coding: utf-8 -*-
"""S（球队实力基线）的三种构造，量化"全季胜率"带来的标签泄漏。

  S_full : 己方全季胜率 - 对手全季胜率              （含被预测那场 -> 有泄漏）
  S_loo  : 去掉本场后的胜率之差                      （leave-one-game-out）
  S_pre  : 只用到本场之前的历史，带 2 场先验的收缩估计（严格"赛前可得"）

同时看 S+B 的增量在这三种构造下是否稳定。
"""
import os, sys, io
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
B = r"C:\Users\gyz20\Desktop\CBA"
D = os.path.join(B, "数据清洗")
TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
Z = ["basket%", "mid%", "three%"]

t1 = pd.read_csv(os.path.join(D, "表1_比赛级_普通.csv"), dtype={"date": str})
t2 = pd.read_csv(os.path.join(D, "表2_比赛级_普通x进阶.csv"), dtype={"date": str})
FRQ = [f"diff_{t}_FREQ%" for t in TAC]
INT = [f"diff_INT_{t}_{z[:-1]}" for t in TAC for z in Z]
G = t1.merge(t2[["game_id"] + INT], on="game_id", how="left", validate="one_to_one")

# ---- 把 401 场展开成 802 行（每队一行），并记录该队在该场的胜负 -----------------------
recs = []
for _, g in G.iterrows():
    hw = 1 if g.home_win == "win" else 0
    recs.append({"game_id": g.game_id, "date": g.date, "team": g.home_team, "win": hw,
                 "margin": g.home_margin, "side": "home"})
    recs.append({"game_id": g.game_id, "date": g.date, "team": g.away_team, "win": 1 - hw,
                 "margin": -g.home_margin, "side": "away"})
R = pd.DataFrame(recs)
R["opp"] = [G.set_index("game_id").loc[r.game_id, "away_team" if r.side == "home" else "home_team"]
            for r in R.itertuples()]
# 每队每场的行号索引（用于合并特征）
Gidx = G.set_index("game_id")

# ---- 三种实力构造 -------------------------------------------------------------------
tot = R.groupby("team").win.agg(["size", "sum"])           # 全季
wr_full = (tot["sum"] / tot["size"])

R = R.sort_values(["team", "date", "game_id"]).reset_index(drop=True)
loo, pre = {}, {}
for tm, sub in R.groupby("team"):
    idx = sub.index.values
    for k, i in enumerate(idx):
        n_all, w_all = len(idx), int(sub.win.sum())
        w_here = int(R.at[i, "win"])
        loo[i] = (w_all - w_here) / (n_all - 1) if n_all > 1 else 0.5
        w_before = int(sub.win.iloc[:k].sum())
        pre[i] = (w_before + 2 * 0.5) / (k + 2)           # 收缩估计，首场回落 0.5
R["wr_full"] = R.team.map(wr_full)
R["wr_loo"] = R.index.map(loo)
R["wr_pre"] = R.index.map(pre)

rows = []
for _, r in R.iterrows():
    g = Gidx.loc[r.game_id]
    sg = 1.0 if r.side == "home" else -1.0
    base = {"game_id": r.game_id, "y": r.win, "margin": r.margin}
    for tag, col in (("full", "wr_full"), ("loo", "wr_loo"), ("pre", "wr_pre")):
        base[f"S_{tag}"] = r[col] - R.loc[(R.game_id == r.game_id) & (R.team == r.opp), col].iloc[0]
    for c in FRQ + INT:
        base[c] = sg * g[c]
    rows.append(base)
X = pd.DataFrame(rows)
print(f"[data] {len(X)} rows | NaN {int(X.isna().sum().sum())}")
print(f"[corr] S_full vs S_loo = {X.S_full.corr(X.S_loo):.4f} | "
      f"S_full vs S_pre = {X.S_full.corr(X.S_pre):.4f} | "
      f"S_loo vs S_pre = {X.S_loo.corr(X.S_pre):.4f}")

def fit_logreg(Xtr, ytr, lam=1.0, iters=60):
    n, p = Xtr.shape
    Xb = np.hstack([np.ones((n, 1)), Xtr]); w = np.zeros(p + 1)
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        Wd = pr * (1 - pr) + 1e-9
        g = Xb.T @ (pr - ytr) / n; g[1:] += lam * w[1:] / n
        H = (Xb * Wd[:, None]).T @ Xb / n; H[1:, 1:] += lam * np.eye(p) / n
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w

def auc(y, s):
    rk = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def cv(cols, lam=1.0, ns=5, nr=5):
    Xm = X[cols].values.astype(float); y = X.y.values.astype(float); gid = X.game_id.values
    oof = np.zeros(len(y))
    for rep in range(nr):
        rng = np.random.default_rng(rep); ug = np.unique(gid); idx = rng.permutation(len(ug))
        for f in [ug[idx[k::ns]] for k in range(ns)]:
            te = np.isin(gid, f); tr = ~te
            mu, sd = Xm[tr].mean(0), Xm[tr].std(0) + 1e-9
            w = fit_logreg((Xm[tr] - mu) / sd, y[tr], lam)
            z = np.hstack([np.ones((te.sum(), 1)), (Xm[te] - mu) / sd]) @ w
            oof[te] += 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    return oof / nr

y = X.y.values.astype(float); cl = (X.margin.abs() <= 5).values
print(f"\n{'模型':34} {'全体':>7} {'焦灼≤5':>8} {'大分差':>8}")
out = {}
for tag, lab in (("full", "S_full  全季胜率（含本场 → 有泄漏）"),
                 ("loo", "S_loo   去掉本场（leave-one-out）"),
                 ("pre", "S_pre   赛前累计（收缩，严格可用）")):
    for name, cols in ((lab, [f"S_{tag}"]),):
        oof = cv(cols); out[f"S_{tag}"] = auc(y, oof)
        print(f"{name:34} {auc(y, oof):7.3f} {auc(y[cl], oof[cl]):8.3f} {auc(y[~cl], oof[~cl]):8.3f}")
print()
for tag, lab in (("full", "S+B · 全季（有泄漏）"), ("loo", "S+B · LOO"), ("pre", "S+B · 赛前可用")):
    cols = [f"S_{tag}"] + INT
    oof = cv(cols)
    inc = auc(y, oof) - out[f"S_{tag}"]
    print(f"{lab:34} {auc(y, oof):7.3f} {auc(y[cl], oof[cl]):8.3f} {auc(y[~cl], oof[~cl]):8.3f}"
          f"   增量 {inc:+.3f}")
