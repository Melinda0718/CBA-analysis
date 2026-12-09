# -*- coding: utf-8 -*-
"""PCA embedding for the auxiliary scatter plot (pure numpy).

Reads 06_cluster_labels.csv, recomputes CLR on the 10 tactic shares, and
writes a 2-D PCA embedding -> 07_embedding_2d.csv

Runnable as a script, and splittable into notebook cells on the "# %%" markers.
"""
# %% [markdown]
# ## Step 11 - PCA embedding (the only projection used in the final deliverable)
#
# The team-game rows are projected to 2-D by PCA on the CLR coordinates.
# This is the auxiliary view used to check whether the tactic profiles form
# visible groups. t-SNE and UMAP were dropped from the final deliverable.

# %%
import os, sys, io
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = r"C:\Users\gyz20\Desktop\CBA"
OUT = os.path.join(BASE, "RQ1_无监督聚类")

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
DELTA = 0.0005

L = pd.read_csv(os.path.join(OUT, "06_cluster_labels.csv"))
S = L[TAC].values.astype(float)

def clr(X, delta=DELTA):
    """Centered log-ratio transform (zero -> delta, renormalised to sum 1)."""
    X = X.copy()
    X[X <= 0] = delta
    X = X / X.sum(1, keepdims=True)
    return np.log(X / np.exp(np.log(X).mean(1, keepdims=True)))

C = clr(S)
print("[embed] CLR", C.shape, flush=True)

# %%
def pca(X, n_comp=2):
    """Project X onto its leading principal axes (via SVD)."""
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:n_comp].T

P = pca(C)
out = pd.DataFrame({"game_id": L.game_id.values,
                    "cluster_Ward_k3": L.cluster_Ward_k3.values,
                    "pca_x": P[:, 0], "pca_y": P[:, 1]})
out.to_csv(os.path.join(OUT, "07_embedding_2d.csv"), index=False, encoding="utf-8-sig")
print("[embed] wrote 07_embedding_2d.csv", out.shape, flush=True)
