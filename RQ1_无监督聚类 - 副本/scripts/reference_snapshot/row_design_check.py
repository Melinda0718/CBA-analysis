# -*- coding: utf-8 -*-
"""验证一个设计要点：802 行（主客两行、特征反号）与 401 行（每场一行、主队视角）
是否给出同样的 AUC？截距是否被消掉（即主客场优势是否被自动移除）？"""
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
INT = [f"diff_INT_{t}_{z[:-1]}" for t in TAC for z in Z]
G = t1.merge(t2[["game_id"] + INT], on="game_id", how="left", validate="one_to_one")

# 赛前累计胜率（收缩）——与 §3.2.1 同一条规则
recs = []
for _, g in G.iterrows():
    hw = 1 if g.home_win == "win" else 0
    recs.append({"game_id": g.game_id, "date": g.date, "team": g.home_team, "win": hw,
                 "margin": g.home_margin, "side": "home"})
    recs.append({"game_id": g.game_id, "date": g.date, "team": g.away_team, "win": 1 - hw,
                 "margin": -g.home_margin, "side": "away"})
R = pd.DataFrame(recs).sort_values(["team", "date", "game_id"]).reset_index(drop=True)
pre = {}
for tm, sub in R.groupby("team"):
    idx = sub.index.values
    for k, i in enumerate(idx):
        pre[i] = (int(sub.win.iloc[:k].sum()) + 1.0) / (k + 2.0)
R["wr_pre"] = R.index.map(pre)
W = R.set_index(["game_id", "side"]).wr_pre
G["S"] = [W[(g, "home")] - W[(g, "away")] for g in G.game_id]

def fit_logreg(Xtr, ytr, lam=1.0, iters=60):
    n, p = Xtr.shape
    Xb = np.hstack([np.ones((n, 1)), Xtr]); w = np.zeros(p + 1)
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        Wd = pr * (1 - pr) + 1e-9
        gr = Xb.T @ (pr - ytr) / n; gr[1:] += lam * w[1:] / n
        H = (Xb * Wd[:, None]).T @ Xb / n; H[1:, 1:] += lam * np.eye(p) / n
        try:
            st = np.linalg.solve(H, gr)
        except np.linalg.LinAlgError:
            break
        w -= st
        if np.abs(st).max() < 1e-9:
            break
    return w

def auc(y, s):
    rk = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

COLS = ["S"] + INT

def cv_rows(Xm, y, gid, ns=5, nr=5, return_w=False):
    oof = np.zeros(len(y)); ws = []
    for rep in range(nr):
        rng = np.random.default_rng(rep); ug = np.unique(gid); idx = rng.permutation(len(ug))
        for f in [ug[idx[k::ns]] for k in range(ns)]:
            te = np.isin(gid, f); tr = ~te
            mu, sd = Xm[tr].mean(0), Xm[tr].std(0) + 1e-9
            w = fit_logreg((Xm[tr] - mu) / sd, y[tr])
            z = np.hstack([np.ones((te.sum(), 1)), (Xm[te] - mu) / sd]) @ w
            oof[te] += 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            ws.append(w[0])
    return (oof / nr, float(np.mean(ws))) if return_w else (oof / nr)

# --- 设计 A：802 行（主客两行，特征反号）---
rows = []
for _, g in G.iterrows():
    hw = 1 if g.home_win == "win" else 0
    for side, y, sg in (("home", hw, 1.0), ("away", 1 - hw, -1.0)):
        rows.append({"game_id": g.game_id, "y": y, "home_row": side == "home",
                     **{c: sg * g[c] for c in COLS}})
A = pd.DataFrame(rows)
oofA, b0A = cv_rows(A[COLS].values.astype(float), A.y.values.astype(float), A.game_id.values, return_w=True)
aucA = auc(A.y.values.astype(float), oofA)
# 只用主队行评估，便于与设计 B 对比
hm = A.home_row.values
aucA_home = auc(A.y.values[hm].astype(float), oofA[hm])
print(f"设计 A  802 行  : 全体 AUC = {aucA:.4f} | 仅用主队行的 AUC = {aucA_home:.4f} | 平均截距 β0 = {b0A:+.4f}")
print(f"        主队行占胜利比例 = {A.y.values[hm].mean():.3f}（主场优势在 802 行里已被对称化 → 应为 0.5）")

# --- 设计 B：401 行（每场一行，主队视角）---
Bb = pd.DataFrame({"game_id": G.game_id, "y": (G.home_win == "win").astype(int)})
for c in COLS:
    Bb[c] = G[c].values
oofB, b0B = cv_rows(Bb[COLS].values.astype(float), Bb.y.values.astype(float), Bb.game_id.values, return_w=True)
aucB = auc(Bb.y.values.astype(float), oofB)
print(f"设计 B  401 行  : 全体 AUC = {aucB:.4f} | 平均截距 β0 = {b0B:+.4f}（>0 = 主场优势）")
print()
print(f"两种设计的 AUC 差异 = {abs(aucA_home - aucB):.4f}")
