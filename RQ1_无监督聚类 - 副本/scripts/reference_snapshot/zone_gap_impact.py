# -*- coding: utf-8 -*-
"""What does "silent zeroing" actually do, and does it matter?  Concrete example + measured impact."""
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

# ============================ 1) 一个真实例子 ============================
print("=" * 92)
print("1) 一个真实例子：Post up 这一格到底发生了什么")
print("=" * 92)
found = 0
for i, r in t2.iterrows():
    for s in ("home", "away"):
        f = r[f"{s}_Post up_FREQ%"]
        zs = (r[f"{s}_Post up_basket%"] + r[f"{s}_Post up_mid%"] + r[f"{s}_Post up_three%"])
        if f > 0.02 and zs == 0:
            print(f"  {r['game_id']}  {r['date']}  {r['home_team']} vs {r['away_team']}   [{s}]")
            print(f"    战术占比 FREQ%                = {f:.3f}   ← 这个战术本场确实用了，占全队进攻 {f:.1%}")
            print(f"    该战术内部三区域占比           = basket {r[f'{s}_Post up_basket%']:.3f}, "
                  f"mid {r[f'{s}_Post up_mid%']:.3f}, three {r[f'{s}_Post up_three%']:.3f}   ← 全是 0")
            print(f"    于是 3 个交互特征 INT 算出来    = "
                  f"{f*r[f'{s}_Post up_basket%']:.4f}, {f*r[f'{s}_Post up_mid%']:.4f}, {f*r[f'{s}_Post up_three%']:.4f}   ← 全变 0")
            print(f"    也就是说：模型看到的是「本场完全没用 Post up」，而不是「用了 {f:.1%}，但不知道打在哪」")
            found += 1
            break
    if found >= 2:
        break

# ============================ 2) 影响有多大 ============================
print()
print("=" * 92)
print("2) 影响到底多大（分口径量化）")
print("=" * 92)
rows = []
tot_freq_mass = 0.0
lost_freq_mass = 0.0
for s in ("home", "away"):
    for t in TAC:
        f = t2[f"{s}_{t}_FREQ%"].values
        zs = np.abs((t2[f"{s}_{t}_basket%"] + t2[f"{s}_{t}_mid%"] + t2[f"{s}_{t}_three%"]).values)
        used = f > 1e-12
        bad = used & (zs <= 1e-12)
        tot_freq_mass += f[used].sum()
        lost_freq_mass += f[bad].sum()
        rows.append({"side": s, "tactic": t, "used_cells": int(used.sum()),
                     "zeroed_cells": int(bad.sum()),
                     "zeroed_rate_%": 100 * bad.sum() / max(used.sum(), 1),
                     "lost_freq_mass": float(f[bad].sum())})
R = pd.DataFrame(rows).groupby("tactic", as_index=False).agg(
    used_cells=("used_cells", "sum"), zeroed_cells=("zeroed_cells", "sum"),
    lost_freq_mass=("lost_freq_mass", "sum"))
R["zeroed_rate_%"] = 100 * R.zeroed_cells / R.used_cells
R = R.sort_values("zeroed_rate_%", ascending=False)
print(R.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print()
print(f"  战术使用总量里被归零的比例 : {100*lost_freq_mass/tot_freq_mass:.3f}%")
print(f"  （即：全部 802 条记录 × 10 个战术的占比之和里，只有这么一点被抹掉）")
games_bad = np.zeros(len(t2), dtype=bool)
for s in ("home", "away"):
    for t in TAC:
        f = t2[f"{s}_{t}_FREQ%"].values
        zs = np.abs((t2[f"{s}_{t}_basket%"] + t2[f"{s}_{t}_mid%"] + t2[f"{s}_{t}_three%"]).values)
        games_bad |= (f > 1e-12) & (zs <= 1e-12)
print(f"  至少有一个战术被归零的比赛 : {int(games_bad.sum())} / {len(t2)} = {100*games_bad.mean():.1f}%")
print(f"  每个具体特征（如 INT_PostUp_basket）的归零率约 : {R['zeroed_rate_%'].max():.0f}% 以内")

# ============================ 3) 实测：插补前后 AUC 差多少 ============================
print()
print("=" * 92)
print("3) 实测：把 323 格按联盟均值插补，AUC 会不会变")
print("=" * 92)
# league-average zone profile per tactic, from cells where the zone data exists
P = {}
for t in TAC:
    bs, ms, ts = [], [], []
    for s in ("home", "away"):
        zs = np.abs((t2[f"{s}_{t}_basket%"] + t2[f"{s}_{t}_mid%"] + t2[f"{s}_{t}_three%"]).values)
        ok = (t2[f"{s}_{t}_FREQ%"].values > 1e-12) & np.isclose(zs, 1.0, atol=0.02)
        bs.append(t2[f"{s}_{t}_basket%"].values[ok]); ms.append(t2[f"{s}_{t}_mid%"].values[ok])
        ts.append(t2[f"{s}_{t}_three%"].values[ok])
    bs, ms, ts = np.concatenate(bs), np.concatenate(ms), np.concatenate(ts)
    v = np.array([bs.mean(), ms.mean(), ts.mean()]); P[t] = v / v.sum()
print("  联盟平均区域分布（用于插补）:")
for t in R.tactic.head(4):
    print(f"    {t:28} basket {P[t][0]:.3f}  mid {P[t][1]:.3f}  three {P[t][2]:.3f}")

INT_raw = [f"diff_INT_{t}_{z[:-1]}" for t in TAC for z in Z]
imp = t2.copy()
n_imp = 0
for s in ("home", "away"):
    for t in TAC:
        f = imp[f"{s}_{t}_FREQ%"].values
        zs = np.abs((imp[f"{s}_{t}_basket%"] + imp[f"{s}_{t}_mid%"] + imp[f"{s}_{t}_three%"]).values)
        m = (f > 1e-12) & (zs <= 1e-12)
        if m.any():
            n_imp += int(m.sum())
            for k, z in enumerate(Z):
                imp.loc[m, f"{s}_{t}_{z}"] = P[t][k]
for s in ("home", "away"):
    for t in TAC:
        for z in Z:
            imp[f"{s}_INT_{t}_{z[:-1]}"] = imp[f"{s}_{t}_FREQ%"] * imp[f"{s}_{t}_{z}"]
for t in TAC:
    for z in Z:
        imp[f"diff_INT_{t}_{z[:-1]}"] = imp[f"home_INT_{t}_{z[:-1]}"] - imp[f"away_INT_{t}_{z[:-1]}"]
print(f"  插补了 {n_imp} 个 (场×侧×战术) 单元")

FRQ = [f"diff_{t}_FREQ%" for t in TAC]
INT_imp = INT_raw
G = t1.merge(t2[["game_id"] + INT_raw], on="game_id", how="left", validate="one_to_one")
Gi = t1.merge(imp[["game_id"] + INT_raw], on="game_id", how="left", validate="one_to_one")

rows = []
_wr_src = pd.concat([t1.home_team, t1.away_team]).value_counts()
_wins = pd.concat([t1.loc[t1.home_win == "win", "home_team"],
                   t1.loc[t1.home_win != "win", "away_team"]]).value_counts().reindex(_wr_src.index, fill_value=0)
WR = (_wins / _wr_src)
for src, tag in ((G, "raw"), (Gi, "imputed")):
    for _, g in src.iterrows():
        hw = 1 if g.home_win == "win" else 0
        for side, y, sg in (("home", hw, 1.0), ("away", 1 - hw, -1.0)):
            r = {"game_id": g.game_id, "y": y, "margin": g.home_margin * (1 if side == "home" else -1),
                 "strength": WR[g.home_team if side == "home" else g.away_team]
                             - WR[g.away_team if side == "home" else g.home_team], "variant": tag}
            for c in FRQ + INT_imp:
                r[c] = sg * g[c]
            rows.append(r)
X = pd.DataFrame(rows)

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

def cv(sub, cols, lam=1.0, ns=5, nr=5):
    Xm = sub[cols].values.astype(float); y = sub.y.values.astype(float); gid = sub.game_id.values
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

print()
print(f"  {'特征集':38} {'全体':>7} {'焦灼≤5':>8} {'大分差':>8}")
for name, cols, tag in [("A  10 占比（不受影响）", FRQ, "raw"),
                        ("B  30 交互 · 原始（有归零）", INT_raw, "raw"),
                        ("B′ 30 交互 · 插补后", INT_raw, "imputed"),
                        ("S+B · 原始", ["strength"] + INT_raw, "raw"),
                        ("S+B′ · 插补后", ["strength"] + INT_raw, "imputed")]:
    sub = X[X.variant == tag]
    oof = cv(sub, cols)
    y = sub.y.values.astype(float); cl = (sub.margin.abs() <= 5).values
    print(f"  {name:38} {auc(y, oof):7.3f} {auc(y[cl], oof[cl]):8.3f} {auc(y[~cl], oof[~cl]):8.3f}")
