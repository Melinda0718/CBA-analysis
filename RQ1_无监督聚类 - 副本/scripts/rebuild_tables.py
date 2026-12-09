# -*- coding: utf-8 -*-
"""Rebuild 表2's auxiliary block from the 9.29 workbook with a strict, auditable rule.

Record identification, in order:
  1. exact (date, team, opponent)
  2. same date + team        -> the source mislabelled that game's opponent
  3. same team + opponent    -> the source filed that game under a different date
  4. unresolved              -> the auxiliary block is left EMPTY and the game is listed,
                                rather than silently filled from an unrelated game whose
                                implied score merely happens to match within tolerance.

The implied score (百回合得分 x 回合数 / 100 == points, tol 2) is used only to CONFIRM a
candidate picked by rules 1-3, never to search for one.
"""
import os, sys, io
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = r"C:\Users\gyz20\Desktop\CBA"
DATA = os.path.join(BASE, "数据清洗")
SRC = os.path.join(BASE, "CBA数据集 不含加时 9.29.xlsx")
TOL, DRY = 2.0, "--write" not in sys.argv

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
ZONES = ["basket%", "mid%", "three%"]
PROP = ["篮下比重", "中距离比重", "三分比重"]
SHOT = [f"{t}_{z}" for t in TAC for z in ZONES]

t1 = pd.read_csv(os.path.join(DATA, "表1_比赛级_普通.csv"), dtype={"date": str})
s1 = pd.read_excel(SRC, sheet_name="Sheet1")
s2 = pd.read_excel(SRC, sheet_name="sheet2")
s3 = pd.read_excel(SRC, sheet_name="sheet3")
for d in (s1, s2, s3):
    d["k_dt"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d["k_tm"] = d["team"].astype(str).str.strip()
    d["k_op"] = d["opponent"].astype(str).str.strip()
assert len(s2) == len(s3), "sheet2 / sheet3 must be row-aligned"

SH2 = s2[SHOT].astype(float).values
PROPV = s3[PROP].astype(float).values
IMPL = (s3["百回合得分"].astype(float) * s3["回合数"].astype(float) / 100.0).values
K3 = {(r["k_dt"], r["k_tm"], r["k_op"]): i for i, r in enumerate(s3.to_dict("records"))}
BY_DT_TM, BY_TM_OP = {}, {}
for i, r in enumerate(s3.to_dict("records")):
    BY_DT_TM.setdefault((r["k_dt"], r["k_tm"]), []).append(i)
    BY_TM_OP.setdefault((r["k_tm"], r["k_op"]), []).append(i)
K1 = {(r["k_dt"], r["k_tm"], r["k_op"]): r for _, r in s1.iterrows()}

def pick(date, tm, op, pts):
    """Return (source index, method, confirmed) or (None, 'unresolved', False)."""
    for meth, cand in (("exact", [K3[(date, tm, op)]] if (date, tm, op) in K3 else []),
                       ("same-date", BY_DT_TM.get((date, tm), [])),
                       ("same-opponent", BY_TM_OP.get((tm, op), []))):
        for j in cand:
            if abs(IMPL[j] - float(pts)) <= TOL:          # confirm only, never search
                return j, meth, True
        if cand and meth != "exact":
            return int(cand[0]), meth, False
    return None, "unresolved", False

rows, methods, unresolved = [], {}, []
for _, g in t1.iterrows():
    date = g["date"]; ht, at = g["home_team"].strip(), g["away_team"].strip()
    rec = {"game_id": g["game_id"], "date": date, "game_type": g["game_type"],
           "home_team": ht, "away_team": at, "home_points": g["home_points"],
           "away_points": g["away_points"], "home_margin": g["home_margin"], "home_win": g["home_win"]}
    aux_ok = True
    for side, tm, op, pts in (("home", ht, at, g["home_points"]), ("away", at, ht, g["away_points"])):
        r1 = K1.get((date, tm, op))
        j, meth, confirmed = pick(date, tm, op, pts)
        methods[meth] = methods.get(meth, 0) + 1
        if r1 is None and j is not None:
            r1 = s1.iloc[j]
        if r1 is None:
            print(f"  !! {g['game_id']} {side}: no FREQ% source for {tm} vs {op}")
            aux_ok = False; continue
        for t in TAC:
            rec[f"{side}_{t}_FREQ%"] = float(r1[f"{t}_FREQ%"])
        rec[f"{side}_Other_FREQ%"] = 1.0 - sum(rec[f"{side}_{t}_FREQ%"] for t in TAC)
        if j is None:
            unresolved.append((g["game_id"], date, side, tm, op))
            aux_ok = False
            for c in SHOT + PROP:
                rec[f"{side}_{c}"] = np.nan
            continue
        if not confirmed:
            print(f"  [unconfirmed] {g['game_id']} {side} {tm} vs {op} ({meth})")
            unresolved.append((g["game_id"], date, side, tm, op))
        for k, c in enumerate(SHOT):
            rec[f"{side}_{c}"] = float(SH2[j, k])
        for k, p in enumerate(PROP):
            rec[f"{side}_{p}"] = float(PROPV[j, k])
    for t in TAC + ["Other"]:
        rec[f"diff_{t}_FREQ%"] = rec[f"home_{t}_FREQ%"] - rec[f"away_{t}_FREQ%"]
    for t in TAC:
        for z in ZONES:
            hv = rec[f"home_INT_{t}_{z[:-1]}"] = rec[f"home_{t}_FREQ%"] * rec[f"home_{t}_{z}"]
            av = rec[f"away_INT_{t}_{z[:-1]}"] = rec[f"away_{t}_FREQ%"] * rec[f"away_{t}_{z}"]
            rec[f"diff_INT_{t}_{z[:-1]}"] = hv - av
    rows.append(rec)

new2 = pd.DataFrame(rows)
# restore the original 198-column order: 表1's 42, then shot, zone-share, INT, diff_INT
COLS = list(t1.columns)
for side in ("home", "away"):
    for t in TAC:
        for z in ZONES:
            COLS.append(f"{side}_{t}_{z}")
for side in ("home", "away"):
    for p in PROP:
        COLS.append(f"{side}_{p}")
for side in ("home", "away"):
    for t in TAC:
        for z in ZONES:
            COLS.append(f"{side}_INT_{t}_{z[:-1]}")
for t in TAC:
    for z in ZONES:
        COLS.append(f"diff_INT_{t}_{z[:-1]}")
assert len(COLS) == 198 and len(set(COLS)) == 198, f"column list is {len(COLS)}"
missing = [c for c in COLS if c not in new2.columns]
assert not missing, f"missing columns: {missing}"
new2 = new2[COLS]
print(f"[order] columns restored to the original 198-column layout")
print(f"\n[methods] {methods}")
print(f"[unresolved/unconfirmed] {len(unresolved)} row-sides")
for u in unresolved:
    print("   ", u)
print(f"\n[shape] {new2.shape} | NaN cells {int(new2.isna().sum().sum())}")

if DRY:
    print("\nDRY RUN - nothing written.")
else:
    new2.to_csv(os.path.join(DATA, "表2_比赛级_普通x进阶.csv"), index=False, encoding="utf-8-sig")
    print(f"\nwrote 表2_比赛级_普通x进阶.csv")
