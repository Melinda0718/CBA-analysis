# -*- coding: utf-8 -*-
"""Win-rate difference between the Ward.D2 k=3 profiles, on the PAIRED subset only,
plus a reverse-causality check on the Handoff story.

Retained analysis
-----------------
Only games where the two teams sit in DIFFERENT profiles carry information
about whether a profile helps you win; when both teams share a profile nothing can be learned.
Within a game exactly one team wins, so the two rows are not independent and the
unpaired 3x2 test is not valid - the paired (Bowker / McNemar) view is the honest one.

Reverse-causality check
-----------------------
"No-Handoff -> win" may really be "leading -> fewer Handoffs". If being comfortably ahead
makes a team stop calling handoff actions, the winner-minus-loser gap in Handoff share
should WIDEN with the final margin, and it should vanish in close games. It is tested
here directly (raw Handoff share, not the cluster label, to avoid circularity).

Writes 09_paired_headtohead.csv, 09_paired_tests.csv, 10_reverse_causality.csv
"""
# %% [markdown]
# ## Step 10 - Head-to-head on the paired subset + reverse-causality check
#
# ### Why the paired subset
#
# The rows are one game x 2, and inside a game exactly one team wins, so the two rows
# are **not independent** - an unpaired chi-square over all rows is invalid. The
# informative subset is the set of games where the two teams play different profiles;
# in the remaining games both teams share a profile and nothing can be learned about which
# profile wins. The paired tests below use only that subset.

# %%
import os, sys, io, math
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = r"C:\Users\gyz20\Desktop\CBA"
OUT = os.path.join(BASE, "RQ1_无监督聚类")
TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]

L = pd.read_csv(os.path.join(OUT, "06_cluster_labels.csv"))
t1 = pd.read_csv(os.path.join(BASE, "数据清洗", "表1_比赛级_普通.csv"), dtype={"date": str})
S = L[TAC].values.astype(float)

def name_of(cl):
    m = S[L.cluster_Ward_k3.values == cl].mean(0)
    if m[6] < 0.01: return "No-Handoff"
    if m[3] < 0.01: return "No-Post-Up"
    return "Balanced"

L["Profile"] = L.cluster_Ward_k3.map(name_of)

# %% [markdown]
# ### Distribution helpers (no scipy)

# %%
def gser(a, x, itmax=300, eps=3e-12):
    ap, s, d = a, 1.0 / a, 1.0 / a
    for _ in range(itmax):
        ap += 1.0; d *= x / ap; s += d
        if abs(d) < abs(s) * eps: break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))

def gcf(a, x, itmax=300, eps=3e-12):
    tiny = 1e-300
    b, c, d = x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, itmax + 1):
        an = -i * (i - a); b += 2.0
        d = an * d + b
        if abs(d) < tiny: d = tiny
        c = b + an / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d; de = d * c; h *= de
        if abs(de - 1.0) < eps: break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h

def chi2_sf(x, df):
    if x <= 0: return 1.0
    a, xx = df / 2.0, x / 2.0
    return 1.0 - gser(a, xx) if xx < a + 1.0 else gcf(a, xx)

def binom_two_sided(k, n):
    if n == 0: return 1.0
    kk = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, x) for x in range(kk + 1)) / 2 ** n)

def holm(pvals):
    p = np.asarray(pvals, dtype=float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def wilson(k, n, z=1.959964):
    if n == 0: return float("nan"), float("nan")
    pp = k / n; d = 1 + z * z / n; c = pp + z * z / (2 * n)
    h = z * math.sqrt(pp * (1 - pp) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d

# ============================================================================
# PART 1 - paired head-to-head on the differing-profile games
# ============================================================================
# %%
# %%
clusters = sorted(L.cluster_Ward_k3.unique())
NAMES = {c: name_of(c) for c in clusters}
M = np.zeros((3, 3), dtype=int)           # M[i][j] = profile i beat profile j
margin_of = {}                            # margin from each row's own perspective
for _, r in t1.iterrows():
    margin_of[(r.game_id, "home")] = float(r.home_margin)
    margin_of[(r.game_id, "away")] = float(-r.home_margin)

n_same = n_diff = 0
for gid, sub in L.groupby("game_id"):
    if len(sub) != 2: continue
    w = sub[sub.win == 1]; l = sub[sub.win == 0]
    if len(w) != 1 or len(l) != 1: continue
    cw, cl = int(w.cluster_Ward_k3.iloc[0]), int(l.cluster_Ward_k3.iloc[0])
    M[cw, cl] += 1
    if cw == cl: n_same += 1
    else: n_diff += 1

print(f"games with different profiles: {n_diff}; same profile: {n_same}", flush=True)
mat = pd.DataFrame(M, index=[f"W={NAMES[c]}" for c in clusters],
                   columns=[f"L={NAMES[c]}" for c in clusters])
print(f"\nwinner-vs-loser matrix ({n_diff} differing-profile games):")
print(mat.to_string(), flush=True)

X2 = sum((M[i, j] - M[j, i]) ** 2 / (M[i, j] + M[j, i])
         for i in range(3) for j in range(i + 1, 3) if M[i, j] + M[j, i] > 0)
p_bowker = chi2_sf(X2, df=3)
print(f"\nBowker symmetry test: X2 = {X2:.4f}, df = 3, p = {p_bowker:.4f}", flush=True)

# %%
pairs = [(0, 1), (0, 2), (1, 2)]
rows = []
for i, j in pairs:
    wij, wji = int(M[i, j]), int(M[j, i]); n_ = wij + wji
    p_exact = binom_two_sided(wij, n_) if n_ else 1.0
    rows.append({"Pair": f"{NAMES[clusters[i]]} vs {NAMES[clusters[j]]}",
                 f"wins_{NAMES[clusters[i]]}": wij, f"wins_{NAMES[clusters[j]]}": wji,
                 "games": n_, "share_first": (wij / n_) if n_ else float("nan"),
                 "p_exact": p_exact})
T = pd.DataFrame(rows)
T["p_holm"] = holm(T.p_exact.values)
T["significant_0.05"] = np.where(T.p_holm < 0.05, "yes", "no")
print(f"\npairwise McNemar (exact binomial, Holm-corrected, {n_diff} paired games):")
print(T.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

# ============================================================================
# PART 2 - reverse causality: does the Handoff gap grow with the final margin?
# ============================================================================
# %% [markdown]
# ### Reverse causality: "No-Handoff -> win", or "leading -> fewer Handoffs"?
#
# If being comfortably ahead is what removes handoffs from the play mix, then
# (a) the winner-minus-loser gap in **raw** Handoff share should widen as the final margin
# grows, and (b) it should essentially disappear in close games. Both are checked below.

# %%
L["margin"] = [margin_of.get((g, s), np.nan) for g, s in zip(L.game_id, L.side)]
L["handoff"] = L["Handoff"].values
games = []
for gid, sub in L.groupby("game_id"):
    if len(sub) != 2: continue
    w = sub[sub.win == 1]; l = sub[sub.win == 0]
    if len(w) != 1 or len(l) != 1: continue
    games.append({"game_id": gid, "margin": float(w.margin.iloc[0]),
                  "abs_margin": abs(float(w.margin.iloc[0])),
                  "win_h": float(w.handoff.iloc[0]), "lose_h": float(l.handoff.iloc[0]),
                  "gap": float(w.handoff.iloc[0]) - float(l.handoff.iloc[0]),
                  "profile_w": w.Profile.iloc[0], "profile_l": l.Profile.iloc[0]})
G = pd.DataFrame(games)
G["bucket"] = pd.cut(G.abs_margin, [0, 5, 10, 20, 200],
                     labels=["1-5 (close)", "6-10", "11-20", "21+ (blowout)"])

print(f"\nHandoff share by final-margin bucket (raw shares, all {len(G)} games):")
buck = G.groupby("bucket", observed=True).agg(
    games=("gap", "size"), win_handoff=("win_h", "mean"), lose_handoff=("lose_h", "mean"),
    gap=("gap", "mean"), gap_sd=("gap", "std"))
buck["gap_t"] = buck.gap / (buck.gap_sd / np.sqrt(buck.games))
buck["gap_p_normal"] = [math.erfc(abs(t) / math.sqrt(2)) for t in buck.gap_t]
print(buck.to_string(float_format=lambda v: f"{v:.4f}"), flush=True)

close = G[G.abs_margin <= 5]
print(f"\nCLOSE games only (margin <= 5): n = {len(close)}")
print(f"  winner mean Handoff share = {close.win_h.mean():.4f}")
print(f"  loser  mean Handoff share = {close.lose_h.mean():.4f}")
print(f"  gap = {close.gap.mean():+.4f}  (sd {close.gap.std():.4f})")
z_close = close.gap.mean() / (close.gap.std() / np.sqrt(len(close)))
sign_k = int((close.gap < 0).sum())
print(f"  z = {z_close:.3f}, p(normal) = {math.erfc(abs(z_close)/math.sqrt(2)):.4f}")
print(f"  winners with LOWER handoff share than losers: {sign_k}/{len(close)} "
      f"(sign test p = {binom_two_sided(sign_k, len(close)):.4f})")

allg = G
z_all = allg.gap.mean() / (allg.gap.std() / np.sqrt(len(allg)))
print(f"\nALL {len(G)} games: gap = {allg.gap.mean():+.4f}, z = {z_all:.3f}, "
      f"p = {math.erfc(abs(z_all)/math.sqrt(2)):.6f}")

r_margin = float(np.corrcoef(G.abs_margin, G.gap)[0, 1])
print(f"correlation(|margin|, winner-loser Handoff gap) = {r_margin:+.4f}  "
      f"(reverse causality predicts a clearly positive value)")
print(f"correlation(margin of winner, winner Handoff share) = "
      f"{float(np.corrcoef(G.margin, G.win_h)[0,1]):+.4f}")

# within-team check: does a team use fewer handoffs in its bigger wins?
wt = []
for tm, sub in L.groupby("team"):
    if len(sub) < 10: continue
    r = np.corrcoef(sub.margin.values, sub.handoff.values)[0, 1]
    if np.isfinite(r): wt.append(r)
print(f"\nwithin-team corr(margin, Handoff share): mean = {np.mean(wt):+.4f} over "
      f"{len(wt)} teams, negative in {int(np.sum(np.array(wt) < 0))}/{len(wt)}")

# %% [markdown]
# ### The decisive check: does the head-to-head advantage survive close games?
#
# If "no Handoff -> win" were a real tactical edge it should also show up in games decided
# by a handful of points. If it is really "leading comfortably -> fewer Handoffs", the edge
# should vanish when the game stayed close. This is the cleanest discriminator available
# without play-by-play data.

# %%
hb_rows = []
for a, b in [("No-Handoff", "Balanced"), ("No-Post-Up", "Balanced")]:
    rec = []
    for gid, sub in L.groupby("game_id"):
        if len(sub) != 2: continue
        w = sub[sub.win == 1]; l = sub[sub.win == 0]
        if len(w) != 1: continue
        wp, lp = w.Profile.iloc[0], l.Profile.iloc[0]
        if {wp, lp} != {a, b}: continue
        rec.append({"a_won": int(wp == a), "am": abs(float(w.margin.iloc[0]))})
    if not rec: continue
    Dm = pd.DataFrame(rec)
    for lo, hi, lab in [(0, 5, "1-5 (close)"), (6, 10, "6-10"),
                        (11, 20, "11-20"), (21, 10 ** 6, "21+ (blowout)")]:
        s = Dm[(Dm.am >= lo) & (Dm.am <= hi)]
        if len(s) == 0: continue
        k, n_ = int(s.a_won.sum()), len(s)
        hb_rows.append({"matchup": f"{a} vs {b}", "bucket": lab, "games": n_,
                        "a_wins": k, "a_share": k / n_, "p_exact": binom_two_sided(k, n_)})
    s = Dm[Dm.am <= 5]; k, n_ = int(s.a_won.sum()), len(s)
    hb_rows.append({"matchup": f"{a} vs {b}", "bucket": "CLOSE ONLY (<=5)", "games": n_,
                    "a_wins": k, "a_share": k / n_, "p_exact": binom_two_sided(k, n_)})
HB = pd.DataFrame(hb_rows)
print("\nhead-to-head win share by game closeness:")
print(HB.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

# ============================================================================
# save
# ============================================================================
mat.to_csv(os.path.join(OUT, "09_paired_headtohead.csv"), encoding="utf-8-sig")
T.to_csv(os.path.join(OUT, "09_paired_tests.csv"), index=False, encoding="utf-8-sig")
buck.to_csv(os.path.join(OUT, "10_reverse_causality.csv"), encoding="utf-8-sig")
HB.to_csv(os.path.join(OUT, "11_headtohead_by_closeness.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame([{"games_same_profile": n_same, "games_diff_profile": n_diff,
               "bowker_X2": X2, "bowker_p": p_bowker,
               "all_gap": float(allg.gap.mean()), "all_gap_p": math.erfc(abs(z_all)/math.sqrt(2)),
               "close_gap": float(close.gap.mean()), "close_gap_p": math.erfc(abs(z_close)/math.sqrt(2)),
               "corr_absmargin_gap": r_margin,
               "within_team_neg_share": float(np.sum(np.array(wt) < 0) / len(wt))}
              ]).to_csv(os.path.join(OUT, "09_paired_summary.csv"), index=False, encoding="utf-8-sig")
print("\nwrote 09_paired_headtohead.csv / 09_paired_tests.csv / 09_paired_summary.csv / "
      "10_reverse_causality.csv / 11_headtohead_by_closeness.csv", flush=True)
