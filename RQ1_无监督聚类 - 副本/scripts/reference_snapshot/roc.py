# -*- coding: utf-8 -*-
"""ROC of the per-cluster win-rate score for the three methods at k = 3.

Reads 06_cluster_labels.csv, scores every team-game row with the win rate of
the cluster it belongs to, and writes the ROC operating points -> 08_roc_k3.csv

Runnable as a script, and splittable into notebook cells on the "# %%" markers.
"""
# %% [markdown]
# ## Step 9 - ROC curves of the three methods at k = 3 (08)
#
# Every team-game row is scored by the win rate of the cluster it sits in, and the ROC
# sweeps that score. Because the score only takes three distinct values (one per cluster)
# the curve is a coarse step function - which is the honest picture of how weak this
# signal is on its own.
#
# **Ward.D2 with k = 3 is the final chosen solution**, so its curve carries the decision.

# %%
import os, sys, io
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = r"C:\Users\gyz20\Desktop\CBA"
OUT = os.path.join(BASE, "RQ1_无监督聚类")

L = pd.read_csv(os.path.join(OUT, "06_cluster_labels.csv"))
win = L.win.values.astype(int)
METHODS = [("cluster_Kmeans_k3", "K-means"),
           ("cluster_PAM_k3", "PAM (k-medoids)"),
           ("cluster_Ward_k3", "Ward.D2")]

# %%
def roc_points(y, s):
    """ROC operating points for a score s (higher s = predicted winner)."""
    order = np.argsort(-s)
    y = y[order]; s = s[order]
    tps = np.cumsum(y); fps = np.cumsum(1 - y)
    P = int(y.sum()); N = int(len(y) - P)
    keep = np.r_[np.where(np.diff(s))[0], len(s) - 1]   # last index of each tie group
    return np.r_[0.0, fps[keep] / N], np.r_[0.0, tps[keep] / P]

def trapezoid(fpr, tpr):
    """Area under the ROC by the trapezoidal rule."""
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))

def rank_auc(y, s):
    """Area under the ROC by the rank statistic (used only as a cross-check)."""
    r = pd.Series(s).rank().values
    n1 = int(y.sum()); n0 = int(len(y) - n1)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

# %%
rows, summary = [], []
for col, disp in METHODS:
    lab = L[col].values
    s = np.zeros(len(lab), dtype=float)
    for j in np.unique(lab):
        s[lab == j] = win[lab == j].mean()
    fpr, tpr = roc_points(win, s)
    a = trapezoid(fpr, tpr)
    rows += [{"Method": disp, "FPR": float(f), "TPR": float(t), "AUC": a}
             for f, t in zip(fpr, tpr)]
    summary.append({"Method": disp, "AUC_trapezoid": a, "AUC_rank": rank_auc(win, s),
                    "Points": len(fpr)})

pd.DataFrame(rows).to_csv(os.path.join(OUT, "08_roc_k3.csv"), index=False, encoding="utf-8-sig")
print(pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
print("[roc] wrote 08_roc_k3.csv", flush=True)
