# -*- coding: utf-8 -*-
"""Robustness of the No-Handoff advantage: home court and team strength confounds."""
import os, sys, io, math
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = r"C:\Users\gyz20\Desktop\CBA"
OUT = os.path.join(BASE, "RQ1_无监督聚类")
TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]

L = pd.read_csv(os.path.join(OUT, "06_cluster_labels.csv"))
S = L[TAC].values.astype(float)

def name_of(cl):
    m = S[L.cluster_Ward_k3.values == cl].mean(0)
    if m[6] < 0.01: return "No-Handoff"
    if m[3] < 0.01: return "No-Post-Up"
    return "Balanced"

L["Profile"] = L.cluster_Ward_k3.map(name_of)

def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d

def binom_two_sided(k, n):
    if n == 0: return 1.0
    kk = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, x) for x in range(kk + 1)) / 2 ** n)

# ---------------------------------------------------------------- 1) home/away
print("=" * 78)
print("1) HOME / AWAY BALANCE  (is the advantage just home court?)")
print("=" * 78)
t = L.groupby("Profile").agg(n=("win", "size"), wins=("win", "sum"),
                             home=("side", lambda s: int((s == "home").sum())))
t["win_rate"] = t.wins / t.n
t["home_share"] = t.home / t.n
print(t.to_string(float_format=lambda v: f"{v:.4f}"))

print("\nwin rate split by venue:")
for prof in ["Balanced", "No-Handoff", "No-Post-Up"]:
    sub = L[L.Profile == prof]
    h = sub[sub.side == "home"]; a = sub[sub.side == "away"]
    print(f"  {prof:12s} home {h.win.mean():.4f} (n={len(h)})   away {a.win.mean():.4f} (n={len(a)})")

# head-to-head No-Handoff vs Balanced, split by which side was home
g = L.groupby("game_id")
rows = []
for gid, sub in g:
    if len(sub) != 2: continue
    w = sub[sub.win == 1]; l = sub[sub.win == 0]
    if len(w) != 1 or len(l) != 1: continue
    wp, lp = w.Profile.iloc[0], l.Profile.iloc[0]
    if wp == lp: continue
    rows.append({"winner": wp, "loser": lp, "winner_side": w.side.iloc[0]})
H = pd.DataFrame(rows)

nh = H[((H.winner == "No-Handoff") & (H.loser == "Balanced")) |
       ((H.winner == "Balanced") & (H.loser == "No-Handoff"))].copy()
nh["nh_won"] = (nh.winner == "No-Handoff").astype(int)
nh["nh_home"] = ((nh.winner == "No-Handoff") & (nh.winner_side == "home")) | \
                ((nh.loser == "No-Handoff") & (nh.winner_side == "away"))
print("\nNo-Handoff vs Balanced head-to-head:")
print(f"  total games                : {len(nh)}")
for lab, m in [("No-Handoff team at HOME", nh.nh_home), ("No-Handoff team AWAY", ~nh.nh_home)]:
    k, n_ = int(nh.nh_won[m].sum()), int(m.sum())
    lo, hi = wilson(k, n_) if n_ else (float("nan"), float("nan"))
    p = binom_two_sided(k, n_)
    print(f"  {lab:26s}: {k}/{n_} = {k/n_:.4f}  (95% CI {lo:.3f}-{hi:.3f}, binomial p={p:.4f})")

# ------------------------------------------------------- 2) team concentration
print("\n" + "=" * 78)
print("2) TEAM CONCENTRATION  (is 'No-Handoff' really just a few good teams?)")
print("=" * 78)
for prof in ["Balanced", "No-Handoff", "No-Post-Up"]:
    sub = L[L.Profile == prof]
    vc = sub.team.value_counts()
    print(f"\n{prof}: n={len(sub)}, distinct teams={sub.team.nunique()}")
    print("   top teams:", ", ".join(f"{k}({v})" for k, v in vc.head(6).items()))
    if prof != "Balanced":
        print(f"   teams accounting for 50% of rows: "
              f"{int((vc.cumsum() / vc.sum() <= 0.5).sum()) + 1}")

# overlap: which teams appear in several profiles
ct = pd.crosstab(L.team, L.Profile)
print("\nteams appearing in MORE THAN ONE profile:", int(((ct > 0).sum(axis=1) > 1).sum()))
print(ct[ct["No-Handoff"] > 0].sort_values("No-Handoff", ascending=False).head(10).to_string())

# ------------------------------------------------- 3) within-team (controls team)
print("\n" + "=" * 78)
print("3) WITHIN-TEAM TEST  (same team, No-Handoff games vs its other games)")
print("=" * 78)
piv = L.pivot_table(index="team", columns="Profile", values="win", aggfunc=["size", "sum"])
teams = [tm for tm in L.team.unique()
         if L[(L.team == tm) & (L.Profile == "No-Handoff")].shape[0] > 0
         and L[(L.team == tm) & (L.Profile != "No-Handoff")].shape[0] > 0]
nh_w = nh_n = ot_w = ot_n = 0
detail = []
for tm in teams:
    sub = L[L.team == tm]
    a = sub[sub.Profile == "No-Handoff"]; b = sub[sub.Profile != "No-Handoff"]
    nh_w += int(a.win.sum()); nh_n += len(a)
    ot_w += int(b.win.sum()); ot_n += len(b)
    detail.append({"team": tm, "NH_games": len(a), "NH_win": a.win.mean(),
                   "other_games": len(b), "other_win": b.win.mean()})
D = pd.DataFrame(detail).sort_values("NH_games", ascending=False)
print(f"teams with both kinds of games: {len(teams)}")
print(D.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
if nh_n and ot_n:
    print(f"\npooled: No-Handoff games {nh_w}/{nh_n} = {nh_w/nh_n:.4f}   "
          f"other games {ot_w}/{ot_n} = {ot_w/ot_n:.4f}")
    n_ = nh_n + ot_n; p0 = (nh_w + ot_w) / n_
    # two-proportion z test (independent approximation) + Fisher exact on the pooled 2x2
    se = math.sqrt(p0 * (1 - p0) * (1 / nh_n + 1 / ot_n))
    z = (nh_w / nh_n - ot_w / ot_n) / se
    from math import erfc
    print(f"  two-proportion z = {z:.3f}, p = {erfc(abs(z)/math.sqrt(2)):.4f}")
    # paired by team: how many teams do better in NH games than their other games
    better = int((D.NH_win > D.other_win).sum()); worse = int((D.NH_win < D.other_win).sum())
    print(f"  teams better in NH: {better}, worse: {worse}, tied: {len(D)-better-worse} "
          f"(sign test p = {binom_two_sided(better, better + worse):.4f})")
