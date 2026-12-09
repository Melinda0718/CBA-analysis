# -*- coding: utf-8 -*-
"""S 是否该加入"主场"处理？比较三种实力构造：

  S_pool   赛前累计胜率差（主客混在一起，当前写法）
  S_venue  主队赛前"主场胜率" − 客队赛前"客场胜率"（分场地）
  S_bt     场地中立的 Bradley-Terry 实力差（含主场项，逐场滚动拟合，无泄漏）

设计：401 行（每场一行，主队视角），标签 = 主队是否获胜；另跑 S+B。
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
INT = [f"diff_INT_{t}_{z[:-1]}" for t in TAC for z in Z]
G = t1.merge(t2[["game_id"] + INT], on="game_id", how="left", validate="one_to_one")
G["y"] = (G.home_win == "win").astype(int)
G = G.sort_values(["date", "game_id"]).reset_index(drop=True)

# ---------- 逐场累计：S_pool 与 S_venue（都带 (W+1)/(N+2) 收缩）----------
hist = {}          # team -> [W_all, N_all, W_home, N_home, W_away, N_away]
def rate(w, n):    return (w + 1.0) / (n + 2.0)
def get(tm):       return hist.get(tm, [0, 0, 0, 0, 0, 0])

# ---------- Bradley-Terry 滚动拟合（场地中立实力 + 主场项）----------
TEAMS = sorted(set(t1.home_team) | set(t1.away_team))
TIDX = {t: i for i, t in enumerate(TEAMS)}
P = len(TEAMS)

def fit_bt(pairs, lam=2.0, iters=40):
    """pairs: list of (home_idx, away_idx, y). 返回 theta(长度 P) 与 mu（主场项）。"""
    if not pairs:
        return np.zeros(P), 0.0
    H = np.array([p[0] for p in pairs]); A = np.array([p[1] for p in pairs])
    y = np.array([float(p[2]) for p in pairs]); n = len(y)
    # 设计矩阵：[主队 one-hot(-1 客队) ... , 1]
    X = np.zeros((n, P + 1))
    X[np.arange(n), H] += 1.0
    X[np.arange(n), A] -= 1.0
    X[:, P] = 1.0                                   # 主场项 mu
    w = np.zeros(P + 1)
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        Wd = pr * (1 - pr) + 1e-9
        g = X.T @ (pr - y) / n
        g[:P] += lam * w[:P] / n                    # 只惩罚实力项，不惩罚 mu
        Hm = (X * Wd[:, None]).T @ X / n
        Hm[np.arange(P), np.arange(P)] += lam / n
        try:
            st = np.linalg.solve(Hm, g)
        except np.linalg.LinAlgError:
            break
        w -= st
        if np.abs(st).max() < 1e-9:
            break
    return w[:P], float(w[P])

Sp, Sv, Sb, Mu = [], [], [], []
pairs = []
for _, g in G.iterrows():
    h, a = g.home_team, g.away_team
    hh, aa = get(h), get(a)
    Sp.append(rate(hh[0], hh[1]) - rate(aa[0], aa[1]))            # 池化
    Sv.append(rate(hh[2], hh[3]) - rate(aa[4], aa[5]))            # 主队主场 − 客队客场
    th, mu = fit_bt(pairs)                                        # 滚动 BT（只用之前的比赛）
    Sb.append(th[TIDX[h]] - th[TIDX[a]]); Mu.append(mu)
    pairs.append((TIDX[h], TIDX[a], g.y))                          # 本场加入历史
    # 更新累计
    for tm, side, win in ((h, 0, g.y), (a, 1, 1 - g.y)):
        r = hist.setdefault(tm, [0, 0, 0, 0, 0, 0])
        r[0] += win; r[1] += 1
        if side == 0: r[2] += win; r[3] += 1
        else:         r[4] += win; r[5] += 1
G["S_pool"], G["S_venue"], G["S_bt"] = Sp, Sv, Sb
print(f"[data] {len(G)} games | 队伍 {P} | BT 主场项 mu 的末值 = {Mu[-1]:+.4f} "
      f"(exp = {np.exp(Mu[-1]):.2f} 倍odds)")
print(f"[corr] S_pool~S_venue = {G.S_pool.corr(G.S_venue):.3f} | "
      f"S_pool~S_bt = {G.S_pool.corr(G.S_bt):.3f} | S_venue~S_bt = {G.S_venue.corr(G.S_bt):.3f}")

def fit_logreg(Xtr, ytr, lam=1.0, iters=60):
    n, p = Xtr.shape
    Xb = np.hstack([np.ones((n, 1)), Xtr]); w = np.zeros(p + 1)
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        Wd = pr * (1 - pr) + 1e-9
        gr = Xb.T @ (pr - ytr) / n; gr[1:] += lam * w[1:] / n
        Hm = (Xb * Wd[:, None]).T @ Xb / n; Hm[1:, 1:] += lam * np.eye(p) / n
        try:
            st = np.linalg.solve(Hm, gr)
        except np.linalg.LinAlgError:
            break
        w -= st
        if np.abs(st).max() < 1e-9:
            break
    return w

def auc(y, s):
    rk = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def cv(cols, ns=5, nr=5):
    Xm = G[cols].values.astype(float); y = G.y.values.astype(float); gid = G.game_id.values
    oof = np.zeros(len(y))
    for rep in range(nr):
        rng = np.random.default_rng(rep); ug = np.unique(gid); idx = rng.permutation(len(ug))
        for f in [ug[idx[k::ns]] for k in range(ns)]:
            te = np.isin(gid, f); tr = ~te
            mu, sd = Xm[tr].mean(0), Xm[tr].std(0) + 1e-9
            w = fit_logreg((Xm[tr] - mu) / sd, y[tr])
            z = np.hstack([np.ones((te.sum(), 1)), (Xm[te] - mu) / sd]) @ w
            oof[te] += 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    return oof / nr

y = G.y.values.astype(float)
print(f"\n{'特征集':26} {'全体 AUC':>9} {'焦灼≤5':>8} {'大分差':>8}")
for lab, cols in [("S_pool  （当前写法）", ["S_pool"]),
                  ("S_venue（分场地）", ["S_venue"]),
                  ("S_bt   （场地中立）", ["S_bt"]),
                  ("S_pool + B", ["S_pool"] + INT),
                  ("S_venue + B", ["S_venue"] + INT),
                  ("S_bt   + B", ["S_bt"] + INT)]:
    oof = cv(cols); cl = (G.home_margin.abs() <= 5).values
    print(f"{lab:26} {auc(y, oof):9.3f} {auc(y[cl], oof[cl]):8.3f} {auc(y[~cl], oof[~cl]):8.3f}")
