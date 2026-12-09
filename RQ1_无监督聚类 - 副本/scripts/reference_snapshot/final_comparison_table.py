# -*- coding: utf-8 -*-
"""按现行规则（S 用赛前可得版 S_pre；不含 C / S+C）重跑完整对比表。

  S     赛前累计胜率差（收缩，严格无泄漏）
  A     10 战术占比差
  B     30 战术x位置交互差
  S+A / S+B
另附 S_loo（去掉本场）作稳健性。所有模型同折、同模型、同指标。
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

recs = []
for _, g in G.iterrows():
    hw = 1 if g.home_win == "win" else 0
    recs.append({"game_id": g.game_id, "date": g.date, "team": g.home_team, "win": hw,
                 "margin": g.home_margin, "side": "home"})
    recs.append({"game_id": g.game_id, "date": g.date, "team": g.away_team, "win": 1 - hw,
                 "margin": -g.home_margin, "side": "away"})
R = pd.DataFrame(recs)
Gi = G.set_index("game_id")
R["opp"] = [Gi.loc[r.game_id, "away_team" if r.side == "home" else "home_team"] for r in R.itertuples()]
R = R.sort_values(["team", "date", "game_id"]).reset_index(drop=True)
loo, pre = {}, {}
for tm, sub in R.groupby("team"):
    idx = sub.index.values
    for k, i in enumerate(idx):
        n_all, w_all = len(idx), int(sub.win.sum())
        w_here = int(R.at[i, "win"])
        loo[i] = (w_all - w_here) / (n_all - 1) if n_all > 1 else 0.5
        pre[i] = (int(sub.win.iloc[:k].sum()) + 1.0) / (k + 2.0)   # 收缩: (胜场+1)/(场次+2)
R["wr_loo"] = R.index.map(loo); R["wr_pre"] = R.index.map(pre)

rows = []
for _, r in R.iterrows():
    g = Gi.loc[r.game_id]; sg = 1.0 if r.side == "home" else -1.0
    o = R[(R.game_id == r.game_id) & (R.team == r.opp)].iloc[0]
    d = {"game_id": r.game_id, "y": r.win, "margin": r.margin,
         "S_pre": r.wr_pre - o.wr_pre, "S_loo": r.wr_loo - o.wr_loo}
    for c in FRQ + INT:
        d[c] = sg * g[c]
    rows.append(d)
X = pd.DataFrame(rows)
print(f"[data] {len(X)} rows | NaN {int(X.isna().sum().sum())} | "
      f"S_pre range {X.S_pre.min():+.3f}..{X.S_pre.max():+.3f}")

def fit_logreg(Xtr, ytr, lam=1.0, iters=60):
    n, p = Xtr.shape
    Xb = np.hstack([np.ones((n, 1)), Xtr]); w = np.zeros(p + 1)
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        Wd = pr * (1 - pr) + 1e-9
        g = Xb.T @ (pr - ytr) / n; g[1:] += lam * w[1:] / n
        H = (Xb * Wd[:, None]).T @ Xb / n; H[1:, 1:] += lam * np.eye(p) / n
        try:
            st = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= st
        if np.abs(st).max() < 1e-9:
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
print(f"\n=== 主口径：S = S_pre（赛前累计胜率差，收缩）===")
print(f"{'模型':16} {'维度':>4} {'全体':>7} {'焦灼≤5':>8} {'大分差':>8}   {'增量':>7}")
M = [("S", ["S_pre"]), ("A", FRQ), ("B", INT), ("S+A", ["S_pre"] + FRQ), ("S+B", ["S_pre"] + INT)]
res = {}
for name, cols in M:
    oof = cv(cols); res[name] = auc(y, oof)
    inc = "" if name in ("S", "A", "B") else f"{auc(y, oof) - res['S']:+.3f}"
    if name == "B":
        inc = f"{auc(y, oof) - res['A']:+.3f} vs A"
    if name == "A":
        inc = f"{auc(y, oof) - res['S']:+.3f} vs S"
    print(f"{name:16} {len(cols):>4} {auc(y, oof):7.3f} {auc(y[cl], oof[cl]):8.3f} "
          f"{auc(y[~cl], oof[~cl]):8.3f}   {inc:>7}")
print(f"\n  关键读数：B − A = {res['B'] - res['A']:+.3f} | S+B − S = {res['S+B'] - res['S']:+.3f}")

print(f"\n=== 稳健性：S = S_loo（去掉本场）===")
print(f"{'模型':16} {'全体':>7} {'焦灼≤5':>8} {'大分差':>8}")
res2 = {}
for name, cols in [("S", ["S_loo"]), ("S+A", ["S_loo"] + FRQ), ("S+B", ["S_loo"] + INT)]:
    oof = cv(cols); res2[name] = auc(y, oof)
    print(f"{name:16} {auc(y, oof):7.3f} {auc(y[cl], oof[cl]):8.3f} {auc(y[~cl], oof[~cl]):8.3f}")
print(f"  S+B − S = {res2['S+B'] - res2['S']:+.3f}")
