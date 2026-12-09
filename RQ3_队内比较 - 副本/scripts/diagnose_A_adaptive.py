# -*- coding: utf-8 -*-
"""A-block experiment: fixed N(0,2.5^2) vs one adaptive tau^2 for the 9 delta.

Does NOT touch the main CSVs. Writes 39_A_adaptive_compare.csv / .json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import bayes_rq3 as B
import bayes_zones as Z

d = B.load()
n = len(d["y"])
base = np.column_stack([np.ones(n), d["home"], d["S"]])
X1 = np.column_stack([base, d["D_w"], d["D_b"]])
SD1 = [20, 10, 5] + [2.5] * 18
idx = list(range(3, 12))          # the 9 delta columns
SEEDS = [11, 12, 13, 14]

print("fit fixed ...")
ff = Z.gibbs_zone(X1, d["y"], d["Z"], SD1, seeds=SEEDS)
print("fit adaptive delta ...")
fa = Z.gibbs_zone(X1, d["y"], d["Z"], SD1, blocks={"A_delta": idx}, seeds=SEEDS)

rows = []
for j, k in enumerate(idx):
    bf, ba = ff["beta"][:, k], fa["beta"][:, k]
    rows.append({
        "战术": B.TAC[j],
        "fixed_mean": float(bf.mean()), "fixed_sd": float(bf.std(ddof=1)),
        "fixed_P>0": float((bf > 0).mean()),
        "adapt_mean": float(ba.mean()), "adapt_sd": float(ba.std(ddof=1)),
        "adapt_P>0": float((ba > 0).mean()),
        "sd_ratio": float(ba.std(ddof=1) / bf.std(ddof=1)),
    })
tab = pd.DataFrame(rows)
tab.to_csv(B.OUT + "/39_A_adaptive_compare.csv", index=False, encoding="utf-8-sig")
out = {
    "tau_mean": float(np.sqrt(fa["tau2"][:, 0]).mean()),
    "tau_sd": float(np.sqrt(fa["tau2"][:, 0]).std(ddof=1)),
    "max_abs_mean_shift": float(np.abs(tab["adapt_mean"] - tab["fixed_mean"]).max()),
    "max_sd_ratio": float(tab["sd_ratio"].max()),
    "min_sd_ratio": float(tab["sd_ratio"].min()),
    "max_abs_P_shift": float(np.abs(tab["adapt_P>0"] - tab["fixed_P>0"]).max()),
}
with open(B.OUT + "/39_A_adaptive_check.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)
print(tab.round(3).to_string(index=False))
print(json.dumps(out, ensure_ascii=False, indent=2))
