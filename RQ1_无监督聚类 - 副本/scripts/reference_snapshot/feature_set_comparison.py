# -*- coding: utf-8 -*-
"""Compare predictive power of the candidate feature sets, with a game-grouped CV.

  A  =  10  diff_FREQ%            (tactic shares only)
  B  =  30  diff_INT              (tactic x shot-location only)
  C  =  40  A + B
  S  =   1  team-strength diff    (baseline: own season win rate - opponent's)

Outcome: did this team win the game.  CV: GroupKFold(5) x 5 repeats keyed on game_id, so the
home and away rows of a game never straddle a split.  Out-of-fold probabilities are pooled and
also split by |final margin| to test whether the signal is a game-state artefact.
"""
import os, sys, io
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
B = r"C:\Users\gyz20\Desktop\CBA"
D = os.path.join(B, "数据清洗")

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
ZONES = ["basket%", "mid%", "three%"]

t1 = pd.read_csv(os.path.join(D, "表1_比赛级_普通.csv"), dtype={"date": str})
t2 = pd.read_csv(os.path.join(D, "表2_比赛级_普通x进阶.csv"), dtype={"date": str})

FRQ = [f"diff_{t}_FREQ%" for t in TAC]
INT = [f"diff_INT_{t}_{z[:-1]}" for t in TAC for z in ZONES]

# the FRQ diffs live in 表1, the INT diffs in 表2 -> join them on game_id
G = t1.merge(t2[["game_id"] + INT], on="game_id", how="left", validate="one_to_one")
assert G[INT].notna().all().all(), "INT columns failed to join"
t1 = G

# ---- build the 802-row view: each game contributes a home row and an away row -------------
rows = []
_n = pd.concat([t1.home_team, t1.away_team]).value_counts()
_w = (pd.concat([t1.loc[t1.home_win == "win", "home_team"],
                 t1.loc[t1.home_win != "win", "away_team"]])
      .value_counts().reindex(_n.index, fill_value=0))   # a 0-win team is absent from value_counts
season_wr = pd.DataFrame({"n": _n, "w": _w})
season_wr["wr"] = season_wr.w / season_wr.n
assert season_wr.notna().all().all(), "team win-rate table has holes"
for _, g in t1.iterrows():
    hw = 1 if g.home_win == "win" else 0
    wr_h = season_wr.loc[g.home_team, "wr"]; wr_a = season_wr.loc[g.away_team, "wr"]
    for side, y, sgn, own_wr, opp_wr in (("home", hw, 1.0, wr_h, wr_a),
                                         ("away", 1 - hw, -1.0, wr_a, wr_h)):
        r = {"game_id": g.game_id, "y": y, "margin": g.home_margin * (1 if side == "home" else -1),
             "strength": own_wr - opp_wr}
        for c in FRQ:
            r[c] = sgn * g[c]
        for c in INT:
            r[c] = sgn * g[c]
        rows.append(r)
X = pd.DataFrame(rows)
print(f"[data] {len(X)} rows ({len(t1)} games x 2) | wins {int(X.y.sum())}")
print(f"[diag ] NaN cells in X: {int(X.isna().sum().sum())} | "
      f"strength range {X.strength.min():+.3f} .. {X.strength.max():+.3f}, "
      f"distinct {X.strength.nunique()}")
_nan = X.isna().sum()
if _nan.sum():
    print("[diag ] columns containing NaN:")
    print(_nan[_nan > 0].to_string())
    print("[diag ] rows with NaN:", int(X.isna().any(axis=1).sum()))

# ---- game-grouped CV ---------------------------------------------------------------------
def fit_logreg(Xtr, ytr, lam=1.0, iters=60):
    n, p = Xtr.shape
    Xb = np.hstack([np.ones((n, 1)), Xtr]); w = np.zeros(p + 1)
    for _ in range(iters):
        pr = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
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
    r = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def cv_oof(cols, lam=1.0, n_splits=5, n_repeats=5, seed=0):
    Xm = X[cols].values.astype(float); y = X.y.values.astype(float)
    gid = X.game_id.values; oof = np.zeros(len(y))
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        ug = np.unique(gid); idx = rng.permutation(len(ug))
        for f in [ug[idx[k::n_splits]] for k in range(n_splits)]:
            te = np.isin(gid, f); tr = ~te
            mu, sd = Xm[tr].mean(0), Xm[tr].std(0) + 1e-9
            w = fit_logreg((Xm[tr] - mu) / sd, y[tr], lam)
            z = np.hstack([np.ones((te.sum(), 1)), (Xm[te] - mu) / sd]) @ w
            oof[te] += 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    return oof / n_repeats

y = X.y.values.astype(float)
close = (X.margin.abs() <= 5).values
sets = {"S   strength (baseline)": ["strength"],
        "A   10 tactic shares": FRQ,
        "B   30 tactic x location": INT,
        "C   40 shares + interactions": FRQ + INT,
        "S+A strength + shares": ["strength"] + FRQ,
        "S+B strength + interactions": ["strength"] + INT,
        "S+C strength + shares + interactions": ["strength"] + FRQ + INT}

print(f"\n{'feature set':40} {'overall':>8} {'d vs S':>8} {'close<=5':>9} {'|m|>5':>8}")
res = {}
oS = None
for name, cols in sets.items():
    oof = cv_oof(cols)
    res[name] = oof
    a = auc(y, oof)
    if oS is None:
        oS = a
    print(f"{name:40} {a:8.3f} {a - oS:+8.3f} {auc(y[close], oof[close]):9.3f} "
          f"{auc(y[~close], oof[~close]):8.3f}")

print()
oA = auc(y, res["A   10 tactic shares"]); oB = auc(y, res["B   30 tactic x location"])
print(f"interactions over the shares alone      : {oB - oA:+.3f} AUC")
print(f"interactions over the strength baseline : {auc(y, res['S+B strength + interactions']) - oS:+.3f} AUC")

