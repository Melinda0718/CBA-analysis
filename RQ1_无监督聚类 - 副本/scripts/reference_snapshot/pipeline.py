# -*- coding: utf-8 -*-
"""CBA offensive-tactic unsupervised clustering pipeline (pure numpy/pandas).

Pipeline (all outputs English):
  00_raw_tactic_shares.csv       <- one row per team per game x 10 tactic shares (unchanged)
  01_clr_data.csv                <- centered log-ratio transform
  02_cluster_indices.csv         <- WSS / Silhouette / CH / DB  (k = 2..6)
  03_stability_ari_ami.csv       <- game-grouped 10-fold x 10-repeat ARI/AMI
  04_cluster_winrate_metrics.csv <- per-cluster win-rate -> AUC/AUPRC/Se/Sp/PPV/NPV/F1
  05_winrate_by_cluster_*.csv    <- per-cluster win rate detail (k = 3)
  06_cluster_labels.csv          <- cluster assignment for every row

Runnable as a script, and splittable into notebook cells on the "# %%" markers.
"""
# %% [markdown]
# # Unsupervised Clustering of CBA Offensive Tactics
#
# **Goal** - group the team-game records (one row per team per game) by their **10 offensive-tactic shares**
# into a small number of interpretable tactical profiles, then ask *which profile wins more*.
#
# **Strict specification**
# - Features: the 10 tactic shares only.
# - Excluded: win, score, margin, possessions, home-away identity.
# - Preprocessing: CLR (centered log-ratio); zero -> 0.0005, renormalised to sum 1.
# - Algorithms: Ward.D2 / PAM (k-medoids) / K-means, k = 2..6.
# - Indices: WSS (elbow), Silhouette, CH, DB; every cluster must hold >= 50 rows.
# - Stability: game-grouped 10-fold x 10 repeats -> median ARI / AMI
#   (> 0.6 Stable, 0.3 - 0.6 Moderate, < 0.3 Unstable).

# %% [markdown]
# ## Step 0 - Setup
#
# Pure numpy / pandas pipeline (no scikit-learn). Every output file is English.

# %%
import os, sys, io, math
import numpy as np, pandas as pd
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = r"C:\Users\gyz20\Desktop\CBA"
OUT = os.path.join(BASE, "RQ1_无监督聚类")

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
ALGOS = ["K-means", "PAM", "Ward.D2"]
ALGO_OUT = {"K-means": "Kmeans", "PAM": "PAM", "Ward.D2": "Ward"}

# %% [markdown]
# ## Step 1 - Raw tactic shares (00)
#
# One record per team per game (home and away are separate rows); the row count is printed below.
# The 10 tactic shares are the features; nothing about the outcome is included here.

# %%
t1 = pd.read_csv(os.path.join(BASE, "数据清洗", "表1_比赛级_普通.csv"), dtype={"date": str})
rows = []
for _, g in t1.iterrows():
    wh = (g.home_win == "win")
    for side, tm, w in [("home", g.home_team, wh), ("away", g.away_team, not wh)]:
        rows.append({"game_id": g.game_id, "side": side, "team": tm, "win": int(w),
                     **{t: g[f"{side}_{t}_FREQ%"] for t in TAC}})
L = pd.DataFrame(rows)
S = L[TAC].values.astype(float)
game_id = L.game_id.values
print(f"[data] {len(L)} team-game rows; wins {L.win.sum()}/{len(L)}", flush=True)

L[["game_id", "side", "team"] + TAC].to_csv(
    os.path.join(OUT, "00_raw_tactic_shares.csv"), index=False, encoding="utf-8-sig")
print("[00] raw shares written", flush=True)

# %% [markdown]
# ## Step 2 - CLR transform (01)
#
# Shares are compositional (they sum to a constant), so they are mapped to CLR
# coordinates: `CLR(x) = ln(x / g(x))` with `g(x)` the geometric mean of the row.

# %%
DELTA = 0.0005

def clr(X, delta=DELTA):
    X = X.copy()
    X[X <= 0] = delta
    X = X / X.sum(1, keepdims=True)
    return np.log(X / np.exp(np.log(X).mean(1, keepdims=True)))

C = clr(S)
n = len(C)
pd.DataFrame(C, columns=[f"clr_{t}" for t in TAC]).assign(
    game_id=game_id, side=L.side, team=L.team, win=L.win).to_csv(
    os.path.join(OUT, "01_clr_data.csv"), index=False, encoding="utf-8-sig")
print("[01] CLR written", flush=True)

# %% [markdown]
# ## Step 3 - Clustering algorithms
#
# Ward.D2 (vectorised Lance-Williams), PAM / k-medoids (Voronoi iteration with
# k-means++ init) and K-means (k-means++ init, 3 restarts).

# %%
def kmeans(X, k, seed, restarts=3, max_iter=100):
    """K-means with k-means++ init and multiple restarts."""
    r = np.random.default_rng(seed); best = None; nn = X.shape[0]
    for _ in range(restarts):
        cen = [X[r.integers(nn)]]
        for _ in range(k - 1):
            d2 = ((X[:, None, :] - np.array(cen)[None, :, :]) ** 2).sum(-1).min(1)
            cen.append(X[r.choice(nn, p=d2 / d2.sum())])
        cen = np.array(cen)
        for _ in range(max_iter):
            lab = ((X[:, None, :] - cen[None, :, :]) ** 2).sum(-1).argmin(1)
            nc = np.array([X[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
            if np.allclose(nc, cen):
                cen = nc; break
            cen = nc
        wss = sum(((X[lab == j] - cen[j]) ** 2).sum() for j in range(k))
        if best is None or wss < best[0]:
            best = (wss, lab, cen)
    return best[0], best[1], best[2]

def kmedoids(X, k, seed, max_iter=30):
    """K-medoids (PAM) with k-means++ init and Voronoi iteration."""
    r = np.random.default_rng(seed); nn = X.shape[0]
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    med = [int(r.integers(nn))]; dmin = D[:, med[0]].copy()
    for _ in range(k - 1):
        med.append(int(r.choice(nn, p=dmin / dmin.sum())))
        dmin = np.minimum(dmin, D[:, med[-1]])
    med = np.array(med); lab = D[:, med].argmin(1)
    for _ in range(max_iter):
        chg = False
        for j in range(k):
            m = lab == j
            if not m.any():
                continue
            idx = np.flatnonzero(m); Dj = D[np.ix_(idx, idx)]
            cand = idx[int(np.argmin(Dj.sum(1)))]
            if cand != med[j]:
                med[j] = cand; chg = True
        if not chg:
            break
        lab = D[:, med].argmin(1)
    return lab, med

def ward_linkage(X):
    """Agglomerative clustering with Ward linkage (vectorised Lance-Williams)."""
    n = X.shape[0]
    X2 = (X ** 2).sum(1)
    D = X2[:, None] + X2[None, :] - 2 * X @ X.T
    np.fill_diagonal(D, np.inf)
    sizes = np.ones(n); Z = np.zeros((n - 1, 4))
    for k in range(n - 1):
        i, j = divmod(int(np.argmin(D)), n); h = D[i, j]
        si, sj = sizes[i], sizes[j]; st = sizes
        D[i, :] = D[:, i] = ((si + st) * D[i, :] + (sj + st) * D[j, :] - st * h) / (si + sj + st)
        sizes[i] = si + sj; sizes[j] = 0
        D[i, i] = np.inf; D[j, :] = np.inf; D[:, j] = np.inf
        Z[k] = [i, j, h, si + sj]
    return Z

def cut_ward(Z, k):
    """Cut the Ward linkage tree into k clusters."""
    n = len(Z) + 1
    par = list(range(n)); sz = [1] * n
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for r_ in range(n - k):
        i, j = int(Z[r_, 0]), int(Z[r_, 1]); ri, rj = f(i), f(j)
        if sz[ri] < sz[rj]:
            ri, rj = rj, ri
        par[rj] = ri; sz[ri] += sz[rj]
    root, lab = {}, np.zeros(n, dtype=int)
    for x in range(n):
        rr = f(x)
        if rr not in root:
            root[rr] = len(root)
        lab[x] = root[rr]
    return lab

def fit(X, algo, k, seed=0):
    if algo == "K-means":
        _, lab, cen = kmeans(X, k, seed); return lab, cen
    if algo == "PAM":
        lab, med = kmedoids(X, k, seed); return lab, X[med]
    return cut_ward(ward_linkage(X), k), None

# %% [markdown]
# ## Step 4 - Quality indices and metrics
#
# WSS (elbow), Silhouette, CH, DB for cluster quality; ARI / AMI for stability;
# AUC / AUPRC / sensitivity / specificity / PPV / NPV / F1 for the win-rate view.

# %%
def inertia(X, lab, k):
    return sum(((X[lab == j] - X[lab == j].mean(0)) ** 2).sum() for j in range(k))

def silhouette(X, lab, k):
    n = len(lab); a = np.zeros(n); b = np.full(n, np.inf)
    for j in range(k):
        m = lab == j
        if m.sum() >= 2:
            d = ((X[m][:, None, :] - X[m][None, :, :]) ** 2).sum(-1)
            a[m] = d.sum(1) / (m.sum() - 1)
        for j2 in range(k):
            if j2 != j:
                b[m] = np.minimum(b[m], ((X[m][:, None, :] - X[lab == j2][None, :, :]) ** 2).sum(-1).mean(1))
    s = (b - a) / np.maximum(a, b)
    s[~np.isfinite(s)] = 0
    return s.mean()

def ch(X, lab, k):
    n = len(lab); ov = X.mean(0)
    SSW = sum(((X[lab == j] - X[lab == j].mean(0)) ** 2).sum() for j in range(k))
    SSB = sum((lab == j).sum() * ((X[lab == j].mean(0) - ov) ** 2).sum() for j in range(k))
    return (SSB / (k - 1)) / (SSW / (n - k))

def db(X, lab, k):
    cen = np.array([X[lab == j].mean(0) for j in range(k)])
    sc = np.array([((X[lab == j] - cen[j]) ** 2).sum(-1).mean() ** 0.5 for j in range(k)])
    v = 0.0
    for i in range(k):
        rs = []
        for j in range(k):
            if i != j:
                rs.append((sc[i] + sc[j]) / max(((cen[i] - cen[j]) ** 2).sum() ** 0.5, 1e-12))
        v += max(rs)
    return v / k

def ari(a, b):
    ai = {v: i for i, v in enumerate(np.unique(a))}; bi = {v: i for i, v in enumerate(np.unique(b))}
    Cm = np.zeros((len(ai), len(bi)))
    for x, y in zip(a, b):
        Cm[ai[x], bi[y]] += 1
    t = Cm.sum(); s1 = Cm.sum(1); s2 = Cm.sum(0)
    idx = (Cm * (Cm - 1) / 2).sum()
    exp = (s1 * (s1 - 1) / 2).sum() * (s2 * (s2 - 1) / 2).sum() / (t * (t - 1) / 2)
    mx = 0.5 * ((s1 * (s1 - 1) / 2).sum() + (s2 * (s2 - 1) / 2).sum())
    return (idx - exp) / max(mx - exp, 1e-12)

def ami(a, b):
    ai = {v: i for i, v in enumerate(np.unique(a))}; bi = {v: i for i, v in enumerate(np.unique(b))}
    Cm = np.zeros((len(ai), len(bi)))
    for x, y in zip(a, b):
        Cm[ai[x], bi[y]] += 1
    P = Cm / Cm.sum(); Pa = P.sum(1); Pb = P.sum(0)
    H = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    MI = sum(P[i, j] * math.log(P[i, j] / (Pa[i] * Pb[j]))
             for i in range(P.shape[0]) for j in range(P.shape[1]) if P[i, j] > 0)
    Ha, Hb = H(Pa), H(Pb); EMI = MI - (Ha + Hb) / 2
    return (MI - EMI) / (max(Ha, Hb) - EMI) if max(Ha, Hb) > 0 else 0.0

def auc(y, s):
    r = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def auprc(y, s):
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y); fp = np.cumsum(1 - y)
    pr = tp / np.maximum(tp + fp, 1e-12); rc = tp / y.sum()
    rc = np.r_[0, rc]; pr = np.r_[1, pr]
    return float(np.sum((rc[1:] - rc[:-1]) * (pr[1:] + pr[:-1]) / 2))

def bm(y, p):
    TP = ((p == 1) & (y == 1)).sum(); FP = ((p == 1) & (y == 0)).sum()
    TN = ((p == 0) & (y == 0)).sum(); FN = ((p == 0) & (y == 1)).sum()
    return dict(Se=TP / (TP + FN), Sp=TN / (TN + FP),
                PPV=TP / (TP + FP) if TP + FP else np.nan,
                NPV=TN / (TN + FN) if TN + FN else np.nan,
                F1=2 * TP / (2 * TP + FP + FN))

# %% [markdown]
# ## Step 5 - Cluster quality on all rows (02)

# %%
print("[1/4] full-data clustering + 4 indices", flush=True)
IND = []
for algo in ALGOS:
    for k in range(2, 7):
        lab, _ = fit(C, algo, k)
        IND.append({"Algorithm": ALGO_OUT[algo], "k": k,
                    "Silhouette": silhouette(C, lab, k), "CH": ch(C, lab, k),
                    "DB": db(C, lab, k), "WSS": inertia(C, lab, k),
                    "Min_Cluster_Size": min(Counter(lab).values())})
pd.DataFrame(IND).to_csv(os.path.join(OUT, "02_cluster_indices.csv"), index=False, encoding="utf-8-sig")
print(pd.DataFrame(IND).to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

# %% [markdown]
# ## Step 6 - Stability: game-grouped 10-fold x 10 repeats (03)
#
# Both rows of a game (home and away) always stay in the same fold, so the
# resampling respects the pairing inside a game.

# %%
print("[2/4] stability (10-fold x 10 repeats)", flush=True)
FULL = {a: {k: [] for k in range(2, 7)} for a in ALGOS}
for rep in range(10):
    r = np.random.default_rng(20260926 + rep)
    ug = np.unique(game_id); idx = r.permutation(len(ug))
    folds = [ug[idx[k::10]] for k in range(10)]
    acc = {a: {k: np.empty(n, dtype=int) for k in range(2, 7)} for a in ALGOS}
    for fold in folds:
        te = np.isin(game_id, fold); tr = ~te
        Tr, Te = C[tr], C[te]
        for algo in ALGOS:
            if algo == "Ward.D2":
                Z = ward_linkage(Tr)
                for k in range(2, 7):
                    ltr = cut_ward(Z, k)
                    cen = np.array([Tr[ltr == j].mean(0) for j in range(k)])
                    acc[algo][k][te] = ((Te[:, None, :] - cen[None, :, :]) ** 2).sum(-1).argmin(1)
                    acc[algo][k][tr] = ltr
            else:
                for k in range(2, 7):
                    ltr, cen = fit(Tr, algo, k, 20260926 + rep)
                    acc[algo][k][te] = ((Te[:, None, :] - cen[None, :, :]) ** 2).sum(-1).argmin(1)
                    acc[algo][k][tr] = ltr
    for a in ALGOS:
        for k in range(2, 7):
            FULL[a][k].append(acc[a][k])

def stab_label(mar):
    return "Stable" if mar > 0.6 else ("Moderate" if mar > 0.3 else "Unstable")

STAB = []
for a in ALGOS:
    for k in range(2, 7):
        vs = FULL[a][k]; ar, am = [], []
        for i in range(10):
            for j in range(i + 1, 10):
                ar.append(ari(vs[i], vs[j])); am.append(ami(vs[i], vs[j]))
        mar = float(np.median(ar))
        STAB.append({"Algorithm": ALGO_OUT[a], "k": k, "Median_ARI": mar,
                     "Median_AMI": float(np.median(am)), "Stability": stab_label(mar)})
pd.DataFrame(STAB).to_csv(os.path.join(OUT, "03_stability_ari_ami.csv"), index=False, encoding="utf-8-sig")
print(pd.DataFrame(STAB).to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

# %% [markdown]
# ## Step 7 - Per-cluster win rate as a predictor (04)

# %%
print("[3/4] per-cluster win-rate prediction", flush=True)
win = L.win.values; RES = []
for a in ALGOS:
    for k in range(2, 7):
        lab, _ = fit(C, a, k); sc = np.zeros(n)
        for j in range(k):
            sc[lab == j] = win[lab == j].mean()
        m = bm(win, (sc >= 0.5).astype(int))
        RES.append({"Algorithm": ALGO_OUT[a], "k": k, "AUC": auc(win, sc),
                    "AUPRC": auprc(win, sc), **m})
pd.DataFrame(RES).to_csv(os.path.join(OUT, "04_cluster_winrate_metrics.csv"), index=False, encoding="utf-8-sig")
print(pd.DataFrame(RES).to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

# %% [markdown]
# ## Step 8 - Cluster labels and per-cluster detail (05, 06)

# %%
print("[4/4] labels + per-cluster detail", flush=True)
for a in ALGOS:
    lab, _ = fit(C, a, 3)
    L[f"cluster_{ALGO_OUT[a]}_k3"] = lab
    g = L.groupby(f"cluster_{ALGO_OUT[a]}_k3").agg(n_games=("win", "size"), wins=("win", "sum"))
    g["win_rate"] = g["wins"] / g["n_games"]
    g.index.name = "cluster"
    g.to_csv(os.path.join(OUT, f"05_winrate_by_cluster_{ALGO_OUT[a]}_k3.csv"), encoding="utf-8-sig")
    print(f"  [{ALGO_OUT[a]} k=3]", {int(j): f"{int(r['n_games'])}/{r['win_rate']:.3f}"
                                     for j, r in g.iterrows()}, flush=True)

_, km4_lab, _ = kmeans(C, 4, 0)
L["cluster_Kmeans_k4"] = km4_lab

L.to_csv(os.path.join(OUT, "06_cluster_labels.csv"), index=False, encoding="utf-8-sig")
print("DONE", flush=True)
