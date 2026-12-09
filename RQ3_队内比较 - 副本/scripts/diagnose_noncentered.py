# -*- coding: utf-8 -*-
"""Non-centered robustness check for the mix block (does not overwrite main CSVs)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import bayes_mix as M
import bayes_rq3 as B
import bayes_zones as Z

d = B.load()
n = len(d["y"])
base = np.column_stack([np.ones(n), d["home"], d["S"]])
X1 = np.column_stack([base, d["D_w"], d["D_b"]])
Wmix, _ = M.mix_matrices(d)
X3 = np.column_stack([X1, Wmix])
ix = list(range(21, 21 + Wmix.shape[1]))
SD = [20, 10, 5] + [2.5] * 18 + [2.5] * 20

f = Z.gibbs_zone(X3, d["y"], d["Z"], SD, blocks={"mix": ix}, seeds=[11, 12, 13, 14],
                 noncentered=True)
tau_chains = [np.asarray(a)[:, 0] for a in f["chains"]["tau2"]]
rhat = B.split_rhat(tau_chains)
ess = Z.ess_chains(tau_chains)

old = pd.read_csv(B.OUT + "/34_bayes_mix_coefficients.csv")
mask = old["区域"] != "three"
new_zeta = f["beta"][:, ix]
# map 20 coefficients to the CSV's non-reference rows (basket/mid per tactic)
rows = old[mask].reset_index(drop=True)
new_mean = new_zeta.mean(0)
delta = np.abs(new_mean - rows["后验均值_每SD"].to_numpy())

out = {
    "tau_rhat": float(rhat),
    "tau_ess": float(ess),
    "tau_sd_mean": float(np.sqrt(f["tau2"][:, 0]).mean()),
    "max_abs_zeta_shift_vs_centered": float(delta.max()),
    "mean_abs_zeta_shift_vs_centered": float(delta.mean()),
    "n_zeta": int(len(delta)),
}
with open(B.OUT + "/38_noncentered_check.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
