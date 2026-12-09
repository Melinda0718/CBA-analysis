# -*- coding: utf-8 -*-
"""Figure geometry + overview SVG (all English, Arial).

Reads 06_cluster_labels.csv, 07_embedding_2d.csv and 08_roc_k3.csv, then:
  * writes figures.json   -> radar / PCA scatter / dendrogram / ROC geometry for GDI+ (PNG+PDF)
  * writes overview.svg   -> pipeline summary + method-comparison table + ROC

Runnable as a script, and splittable into notebook cells on the "# %%" markers.
"""
# %% [markdown]
# ## Step 12 - Figures
#
# Figures, all English text in Arial:
# * `radar_Ward_k3` : tactic-share profile per cluster (the interpretation/naming figure).
#   Only the Ward.D2 k=3 radar is kept - combined with the rest it reads best.
# * `scatter_pca_Ward_k3` : PCA projection colored by the Ward.D2 k=3 clusters
# * `dendrogram_Ward_k3` : Ward agglomerative tree
# * `roc_k3` : ROC of the per-cluster win-rate score for the three methods at k = 3
# * `overview.svg` : one-shot pipeline summary + method-comparison table + ROC
#
# Tune the constants in this cell to adjust the look of every figure.

# %%
import os, sys, io, math, json
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = r"C:\Users\gyz20\Desktop\CBA"
OUT = os.path.join(BASE, "RQ1_无监督聚类")

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
TAC_LBL = ["Transition", "PnR Handler", "Isolation", "Post-Up", "Spot-Up",
           "Off-Screen", "Handoff", "Cut", "PnR Roll", "Putback"]
TAC_SHORT = ["Transition", "PnR-BH", "Isolation", "Post-Up", "Spot-Up",
             "Off-Scr", "Handoff", "Cut", "PnR-RM", "Putback"]
COLORS = [(231, 76, 60), (41, 128, 185), (39, 174, 96), (142, 68, 173), (243, 156, 18), (22, 160, 133)]
COL_HEX = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad", "#f39c12", "#16a085"]
SHORT = {"No-Handoff Offense": "No-Handoff", "No-Post-Up Offense": "No-Post-Up",
         "Balanced Offense": "Balanced", "Transition & Spot-Up": "Transition & Spot-Up"}
METHOD_COL = {"Ward.D2": "#2980b9", "K-means": "#27ae60", "PAM (k-medoids)": "#8e44ad"}
METHOD_RGB = {"Ward.D2": (41, 128, 185), "K-means": (39, 174, 96), "PAM (k-medoids)": (142, 68, 173)}

L = pd.read_csv(os.path.join(OUT, "06_cluster_labels.csv"))
S = L[TAC].values.astype(float)
E = pd.read_csv(os.path.join(OUT, "07_embedding_2d.csv"))
ROC = pd.read_csv(os.path.join(OUT, "08_roc_k3.csv"))
GLOBAL_TRANS = S[:, 0].mean()
FINAL_CHOICE = "Ward.D2, k = 3"

DELTA = 0.0005
def clr(X, delta=DELTA):
    X = X.copy(); X[X <= 0] = delta; X = X / X.sum(1, keepdims=True)
    return np.log(X / np.exp(np.log(X).mean(1, keepdims=True)))

# %% [markdown]
# ### Cluster interpretation naming
#
# The clusters are separated by two clean *absence* signatures, so the name is
# derived from the data (zero Handoff / zero Post-Up) instead of being hardcoded.

# %%
def name_clusters(lab, k):
    names = []
    for j in range(k):
        m = S[lab == j].mean(0)
        handoff, postup, trans = m[6], m[3], m[0]
        if handoff < 0.01:
            names.append("No-Handoff Offense")
        elif postup < 0.01:
            names.append("No-Post-Up Offense")
        elif trans > GLOBAL_TRANS * 1.05:
            names.append("Transition & Spot-Up")
        else:
            names.append("Balanced Offense")
    return names

def names_for(col, k):
    lab = L[col].values
    return name_clusters(lab, k), lab

# %% [markdown]
# ### Radar charts

# %%
def radar(display, col, k, fname):
    names, lab = names_for(col, k)
    W, H = 2000, 1280
    cx, cy, R = 640, 560, 400
    means = np.array([S[lab == j].mean(0) for j in range(k)])
    mx = max(means.max(), 0.2)
    ang = [math.pi / 2 - 2 * math.pi * i / 10 for i in range(10)]

    polys, lines, texts = [], [], []
    texts.append({"pos": [W / 2, 40], "text": f"{display} - Tactic-Profile Radar (k={k})",
                  "size": 38, "color": [0, 0, 0], "anchor": 1, "bold": True})
    for g in (0.25, 0.5, 0.75, 1.0):
        rr = R * g
        polys.append({"pts": [[cx + rr * math.cos(a), cy - rr * math.sin(a)] for a in ang],
                      "fill": None, "stroke": [210, 210, 210], "width": 2})
    for a, nm in zip(ang, TAC_LBL):
        lines.append({"p1": [cx, cy], "p2": [cx + R * math.cos(a), cy - R * math.sin(a)],
                      "color": [200, 200, 200], "width": 1.5})
        tx, ty = cx + (R + 40) * math.cos(a), cy - (R + 40) * math.sin(a)
        anc = 1 if abs(math.cos(a)) < 0.35 else (0 if math.cos(a) > 0 else 2)
        texts.append({"pos": [tx, ty], "text": nm, "size": 24, "color": [40, 40, 40],
                      "anchor": anc, "bold": False})
    for j in range(k):
        pts = [[cx + R * means[j, i] / mx * math.cos(ang[i]),
                cy - R * means[j, i] / mx * math.sin(ang[i])] for i in range(10)]
        polys.append({"pts": pts, "fill": [COLORS[j][0], COLORS[j][1], COLORS[j][2], 32],
                      "stroke": COLORS[j], "width": 5})
    lx, ly = 1280, 150
    texts.append({"pos": [lx, 110], "text": "Cluster interpretation", "size": 26,
                  "color": [0, 0, 0], "anchor": 0, "bold": True})
    for j in range(k):
        n_ = int((lab == j).sum()); wr = L.win[lab == j].mean()
        polys.append({"pts": [[lx, ly], [lx + 30, ly], [lx + 30, ly + 30], [lx, ly + 30]],
                      "fill": list(COLORS[j]) + [255], "stroke": COLORS[j], "width": 2})
        texts.append({"pos": [lx + 46, ly + 15],
                      "text": f"C{j}  {names[j]}   (n={n_}, win {wr:.1%})",
                      "size": 24, "color": [0, 0, 0], "anchor": 0, "bold": False})
        ly += 78
    return {"name": fname, "w": W, "h": H, "polys": polys, "lines": lines, "texts": texts}

# %% [markdown]
# ### PCA scatter
#
# Each cluster also gets a **95% confidence ellipse**: the covariance ellipse scaled by the
# chi-square 95% quantile with 2 degrees of freedom (chi2 = 5.991), i.e. the region that holds
# about 95% of the cluster if the points were bivariate normal. A hollow ring marks the centroid.

# %%
CHI2_95_2DF = 5.9914645          # chi-square 0.95 quantile, 2 degrees of freedom

def ci_ellipse(px, py, n_pts=96, scale=CHI2_95_2DF):
    """95% confidence ellipse of a 2-D cloud -> (polygon points, centroid)."""
    if len(px) < 3:
        return None, None
    mu = np.array([px.mean(), py.mean()])
    cov = np.atleast_2d(np.cov(np.vstack([px, py]))) + np.eye(2) * 1e-9
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    t = np.linspace(0.0, 2.0 * np.pi, n_pts)
    unit = np.vstack([np.cos(t), np.sin(t)])
    off = vecs @ (np.sqrt(scale * vals)[:, None] * unit)
    return np.column_stack([off[0] + mu[0], off[1] + mu[1]]), mu

def scatter(display, xs, ys, lab, names, ax1, ax2, fname):
    W, H = 1600, 1200
    x0, x1, y0, y1 = 120, 1480, 140, 980
    px = np.percentile(xs, [0.5, 99.5]); py = np.percentile(ys, [0.5, 99.5])
    # build the 95% ellipses in DATA units first, then widen the axes so every ellipse fits
    ell_raw = {j: ci_ellipse(xs[lab == j], ys[lab == j]) for j in range(len(names))}
    lox, hix, loy, hiy = float(px[0]), float(px[1]), float(py[0]), float(py[1])
    for ep, _ in ell_raw.values():
        if ep is None:
            continue
        lox = min(lox, float(ep[:, 0].min())); hix = max(hix, float(ep[:, 0].max()))
        loy = min(loy, float(ep[:, 1].min())); hiy = max(hiy, float(ep[:, 1].max()))
    padx, pady = 0.04 * (hix - lox), 0.04 * (hiy - loy)
    lox -= padx; hix += padx; loy -= pady; hiy += pady
    sx = (x1 - x0) / max(hix - lox, 1e-9); sy = (y1 - y0) / max(hiy - loy, 1e-9)
    X = (xs - lox) * sx + x0; Y = (ys - loy) * sy + y0

    polys, lines, texts, circles = [], [], [], []
    texts.append({"pos": [W / 2, 40], "text": f"Cluster Projection - {display} (colored by Ward.D2, k=3)",
                  "size": 36, "color": [0, 0, 0], "anchor": 1, "bold": True})
    for (a, b), (c, d) in [((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))]:
        lines.append({"p1": [a, b], "p2": [c, d], "color": [180, 180, 180], "width": 2})
    texts.append({"pos": [(x0 + x1) / 2, y1 + 44], "text": ax1, "size": 26, "color": [0, 0, 0], "anchor": 1, "bold": False})
    texts.append({"pos": [x0 - 46, (y0 + y1) / 2], "text": ax2, "size": 26, "color": [0, 0, 0], "anchor": 1, "bold": False})
    for j in range(len(names)):
        m = lab == j
        circles.append({"x": X[m].tolist(), "y": Y[m].tolist(), "r": 4.0,
                        "fill": list(COLORS[j]) + [150], "stroke": None, "width": 0})
    # 95% confidence ellipses + centroid markers (polys render behind the point circles)
    for j in range(len(names)):
        m = lab == j
        ep, mu = ci_ellipse(X[m], Y[m])
        if ep is None:
            continue
        polys.append({"pts": ep.tolist(), "fill": list(COLORS[j]) + [26],
                      "stroke": COLORS[j], "width": 4})
        circles.append({"x": [float(mu[0])], "y": [float(mu[1])], "r": 9.0,
                        "fill": [255, 255, 255, 240], "stroke": list(COLORS[j]), "width": 3})
    texts.append({"pos": [x0, y1 + 96],
                  "text": "shaded ellipse = 95% confidence ellipse (chi-square, 2 df); ring = centroid",
                  "size": 20, "color": [120, 120, 120], "anchor": 0, "bold": False})
    # legend moved below the plot, well clear of the title
    lx, ly = 140, 1130
    for j in range(len(names)):
        n_ = int((lab == j).sum()); wr = L.win[lab == j].mean()
        circles.append({"x": [lx], "y": [ly], "r": 10.0, "fill": list(COLORS[j]) + [255], "stroke": None, "width": 0})
        texts.append({"pos": [lx + 24, ly], "text": f"{SHORT[names[j]]} (n={n_}, win {wr:.1%})",
                      "size": 22, "color": [0, 0, 0], "anchor": 0, "bold": False})
        lx += 500
    return {"name": fname, "w": W, "h": H, "polys": polys, "lines": lines,
            "texts": texts, "circles": circles}

# %% [markdown]
# ### Dendrogram

# %%
def ward_linkage(X):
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

def dendrogram(fname):
    C = clr(S)
    n = len(C); Z = ward_linkage(C); lab = L["cluster_Ward_k3"].values
    W, H = 3400, 1400; sx = W / n
    x = np.zeros(2 * n - 1); y = np.zeros(2 * n - 1); x[:n] = np.arange(n)
    hmax = max(np.sqrt(Z[:, 2]).max(), 1e-9)
    for kk in range(n - 1):
        i, j, h, _ = Z[kk]; nd = n + kk
        x[nd] = (x[int(i)] + x[int(j)]) / 2; y[nd] = 1120 * math.sqrt(h) / hmax
    lines, texts = [], []
    texts.append({"pos": [W / 2, 34], "text": f"Ward.D2 Agglomerative Clustering Dendrogram (leaves colored by k=3, n={n})",
                  "size": 40, "color": [0, 0, 0], "anchor": 1, "bold": True})
    for kk in range(n - 1):
        i, j, h, _ = Z[kk]; nd = n + kk
        xi, xj, xn = x[int(i)] * sx, x[int(j)] * sx, x[nd] * sx
        yi, yj, yn = y[int(i)], y[int(j)], y[nd]
        for (a, ya), (b, yb) in [((xi, yi), (xi, yn)), ((xj, yj), (xj, yn)), ((xi, yn), (xj, yn))]:
            lines.append({"p1": [a, 1320 - ya], "p2": [b, 1320 - yb], "color": [190, 190, 190], "width": 1})
    for i in range(n):
        col = COLORS[int(lab[i]) % len(COLORS)]
        lines.append({"p1": [i * sx, 1320], "p2": [i * sx, 1280], "color": col, "width": 2})
    texts.append({"pos": [W / 2, 1360], "text": "leaves (bottom) colored by k=3 cluster; vertical axis = Ward distance",
                  "size": 24, "color": [100, 100, 100], "anchor": 1, "bold": False})
    return {"name": fname, "w": W, "h": H, "polys": [], "lines": lines, "texts": texts}

# %% [markdown]
# ### ROC of the three methods at k = 3

# %%
def roc_figure(fname):
    """ROC curve per method; Ward.D2 (the final choice) is drawn thickest on top."""
    W, H = 1500, 1300
    x0, x1, y0, y1 = 190, 1090, 170, 1070          # square plot box
    PX = lambda f: x0 + f * (x1 - x0)
    PY = lambda t: y1 - t * (y1 - y0)
    lines, texts, circles = [], [], []

    texts.append({"pos": [W / 2, 44], "text": "ROC - Per-Cluster Win-Rate Score (k = 3)",
                  "size": 38, "color": [0, 0, 0], "anchor": 1, "bold": True})
    texts.append({"pos": [W / 2, 88], "text": f"Final choice: {FINAL_CHOICE}",
                  "size": 26, "color": [31, 92, 150], "anchor": 1, "bold": True})
    texts.append({"pos": [x0, 136], "text": "True Positive Rate (Sensitivity)",
                  "size": 24, "color": [0, 0, 0], "anchor": 0, "bold": False})

    # grid + ticks
    for g in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        lines.append({"p1": [PX(g), y0], "p2": [PX(g), y1], "color": [238, 238, 238], "width": 1})
        lines.append({"p1": [x0, PY(g)], "p2": [x1, PY(g)], "color": [238, 238, 238], "width": 1})
        texts.append({"pos": [PX(g), y1 + 30], "text": f"{g:.1f}", "size": 20,
                      "color": [90, 90, 90], "anchor": 1, "bold": False})
        texts.append({"pos": [x0 - 14, PY(g)], "text": f"{g:.1f}", "size": 20,
                      "color": [90, 90, 90], "anchor": 2, "bold": False})
    for (a, b), (c, d) in [((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)),
                           ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))]:
        lines.append({"p1": [a, b], "p2": [c, d], "color": [170, 170, 170], "width": 2})
    # chance line
    lines.append({"p1": [x0, y1], "p2": [x1, y0], "color": [180, 180, 180], "width": 2})
    texts.append({"pos": [PX(0.76), PY(0.70)], "text": "chance", "size": 20,
                  "color": [150, 150, 150], "anchor": 1, "bold": False})

    # curves (PAM / K-means first, Ward.D2 last so it sits on top)
    for disp, wdt in [("PAM (k-medoids)", 4), ("K-means", 4), ("Ward.D2", 8)]:
        rgb = METHOD_RGB[disp]
        sub = ROC[ROC.Method == disp].sort_values("FPR")
        pts = [(PX(f), PY(t)) for f, t in zip(sub.FPR.values, sub.TPR.values)]
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            lines.append({"p1": [ax, ay], "p2": [bx, by], "color": list(rgb), "width": wdt})
        for ax, ay in pts:
            circles.append({"x": [ax], "y": [ay], "r": 7.0,
                            "fill": list(rgb) + [255], "stroke": None, "width": 0})

    texts.append({"pos": [(x0 + x1) / 2, y1 + 74], "text": "False Positive Rate (1 - Specificity)",
                  "size": 24, "color": [0, 0, 0], "anchor": 1, "bold": False})

    # legend (single row underneath)
    ly = 1226
    for disp, lx in [("Ward.D2", 170), ("K-means", 640), ("PAM (k-medoids)", 930)]:
        rgb = METHOD_RGB[disp]; a = float(ROC[ROC.Method == disp].AUC.iloc[0])
        circles.append({"x": [lx], "y": [ly], "r": 11.0, "fill": list(rgb) + [255], "stroke": None, "width": 0})
        tag = "   (final choice)" if disp == "Ward.D2" else ""
        texts.append({"pos": [lx + 22, ly], "text": f"{disp}   AUC {a:.3f}{tag}",
                      "size": 22, "color": list(rgb) if disp == "Ward.D2" else [40, 40, 40],
                      "anchor": 0, "bold": disp == "Ward.D2"})
    return {"name": fname, "w": W, "h": H, "polys": [], "lines": lines,
            "texts": texts, "circles": circles}

# %% [markdown]
# ### Assemble figures.json (consumed by scripts/draw.ps1 -> PNG, scripts/pdf.py -> PDF)

# %%
figs = []
# Only the Ward.D2 k=3 radar is kept: combined with the other figures it reads best.
figs.append(radar("Ward.D2", "cluster_Ward_k3", 3, "radar_Ward_k3"))

ward_names, ward_lab = names_for("cluster_Ward_k3", 3)
figs.append(scatter("PCA", E.pca_x.values, E.pca_y.values, ward_lab, ward_names, "PC1", "PC2", "scatter_pca_Ward_k3"))
figs.append(dendrogram("dendrogram_Ward_k3"))
figs.append(roc_figure("roc_k3"))

with open(os.path.join(BASE, "_figures.json"), "w", encoding="utf-8") as f:
    json.dump({"figures": figs}, f, ensure_ascii=False)
print("[plot] wrote _figures.json with", len(figs), "figures", flush=True)

# %% [markdown]
# ### Overview SVG (pipeline summary + comparison table + ROC + head-to-head)

# %%
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def svg_poly(pts, fill, stroke, sw, opacity=1.0):
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    fo = f' fill="{fill}" fill-opacity="{opacity}"' if fill else ' fill="none"'
    so = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
    return f'<polygon points="{p}"{fo}{so}/>'

def svg_circle(cx, cy, r, fill, opacity=1.0, stroke=None, sw=1.0):
    so = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.2f}" fill="{fill}" fill-opacity="{opacity}"{so}/>'

def svg_rect(x, y, w, h, fill="none", stroke=None, sw=1.0):
    so = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"{so}/>'

def svg_text(x, y, s, size=16, anchor="middle", bold=False, fill="#222"):
    w = ' font-weight="bold"' if bold else ''
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="Arial" font-size="{size}"{w} fill="{fill}">{esc(s)}</text>'

# ---- comparison data (k = 3) ----
ind = pd.read_csv(os.path.join(OUT, "02_cluster_indices.csv"))
stab = pd.read_csv(os.path.join(OUT, "03_stability_ari_ami.csv"))
k4 = ind[(ind.Algorithm == "Kmeans") & (ind.k == 4)].iloc[0]
minclus = {c: int(L[c].value_counts().min())
           for c in ["cluster_Ward_k3", "cluster_Kmeans_k3", "cluster_PAM_k3"]}
comp = []
for csvname, disp in [("Ward", "Ward.D2"), ("Kmeans", "K-means"), ("PAM", "PAM (k-medoids)")]:
    i3 = ind[(ind.Algorithm == csvname) & (ind.k == 3)].iloc[0]
    s3 = stab[(stab.Algorithm == csvname) & (stab.k == 3)].iloc[0]
    comp.append({"Method": disp,
                 "Silhouette": float(i3.Silhouette), "CH": float(i3.CH), "DB": float(i3.DB),
                 "MinCluster": minclus[f"cluster_{csvname}_k3"],
                 "MedianARI": float(s3.Median_ARI), "Stability": s3.Stability})
AUC_OF = {m: float(ROC[ROC.Method == m].AUC.iloc[0]) for m in ROC.Method.unique()}

# ---- paired head-to-head + reverse-causality data (Step 10 outputs) ----
mat = pd.read_csv(os.path.join(OUT, "09_paired_headtohead.csv"), index_col=0)
ptab = pd.read_csv(os.path.join(OUT, "09_paired_tests.csv"))
psum = pd.read_csv(os.path.join(OUT, "09_paired_summary.csv")).iloc[0]
rcs = pd.read_csv(os.path.join(OUT, "10_reverse_causality.csv"))
hb = pd.read_csv(os.path.join(OUT, "11_headtohead_by_closeness.csv"))

def mval(w, l):
    return int(mat.loc[f"W={w}", f"L={l}"])

def pholm(pair):
    return float(ptab.loc[ptab.Pair == pair, "p_holm"].iloc[0])

OW, OH = 1640, 1180
svg = ['<?xml version="1.0" encoding="UTF-8"?>',
       f'<svg xmlns="http://www.w3.org/2000/svg" width="{OW}" height="{OH}" font-family="Arial">',
       f'<rect width="{OW}" height="{OH}" fill="white"/>',
       svg_text(OW / 2, 30, "Unsupervised Clustering of CBA Offensive Tactics - Analytical Pipeline",
                24, "middle", True, "#111")]
# final-choice badge
svg.append(svg_rect(OW / 2 - 218, 44, 436, 32, fill="#eaf2fb", stroke="#2980b9", sw=1.5))
svg.append(svg_text(OW / 2, 65, f"Final choice: {FINAL_CHOICE}", 16, "middle", True, "#1f5c96"))

# ---- pipeline panels ----
margin, gap, y0, panel_w, panel_h = 24, 44, 86, 283, 330
titles = ["1. Tactic Shares", "2. CLR Transform", "3. Clustering", "4. PCA Embedding", "5. Radar + Naming"]

def panel_x(i):
    return margin + i * (panel_w + gap)

# panel 1: bar chart
x = panel_x(0)
svg.append(svg_text(x + panel_w / 2, y0 + 24, titles[0], 15, "middle", True))
g = S.mean(0); gmax = g.max()
bar_top = y0 + 40; bar_h = 268 / 10
for i in range(10):
    w = g[i] / gmax * (panel_w - 92)
    yy = bar_top + i * bar_h
    svg.append(svg_rect(x + 76, yy + 1, w, bar_h - 4, fill="#2980b9"))
    svg.append(svg_text(x + 70, yy + bar_h / 2 + 3, TAC_SHORT[i], 9.5, "end", False, "#333"))

# panel 2: CLR
x = panel_x(1)
svg.append(svg_text(x + panel_w / 2, y0 + 24, titles[1], 15, "middle", True))
svg.append(svg_text(x + panel_w / 2, y0 + 74, "CLR(x)", 21, "middle", True, "#c0392b"))
svg.append(svg_text(x + panel_w / 2, y0 + 106, "= ln( x / g(x) )", 18, "middle", False, "#333"))
svg.append(svg_text(x + panel_w / 2, y0 + 144, "g(x) = geometric mean", 13, "middle", False, "#666"))
svg.append(svg_text(x + panel_w / 2, y0 + 184, "10 shares -> 10 CLR coords", 13, "middle", False, "#333"))
svg.append(svg_text(x + panel_w / 2, y0 + 224, "(zero -> 0.0005,", 11.5, "middle", False, "#888"))
svg.append(svg_text(x + panel_w / 2, y0 + 242, "renormalized to sum 1)", 11.5, "middle", False, "#888"))
svg.append(svg_text(x + panel_w / 2, y0 + 278, "removes the unit-sum", 11.5, "middle", False, "#888"))
svg.append(svg_text(x + panel_w / 2, y0 + 296, "constraint", 11.5, "middle", False, "#888"))

# panel 3: clustering
x = panel_x(2)
svg.append(svg_text(x + panel_w / 2, y0 + 24, titles[2], 15, "middle", True))
yy = y0 + 58
for name, c in [("Ward.D2", "#2980b9"), ("PAM (k-medoids)", "#8e44ad"), ("K-means", "#27ae60")]:
    svg.append(svg_circle(x + 26, yy, 6, c))
    svg.append(svg_text(x + 40, yy + 4, name, 13, "start"))
    yy += 28
svg.append(svg_text(x + panel_w / 2, y0 + 152, "k = 2 - 6", 15, "middle", True, "#333"))
svg.append(svg_text(x + panel_w / 2, y0 + 186, "Indices:", 14, "middle", True, "#333"))
for i, lab in enumerate(["WSS (elbow)", "Silhouette", "CH", "DB"]):
    svg.append(svg_text(x + panel_w / 2, y0 + 210 + i * 22, lab, 12.5, "middle", False, "#555"))
svg.append(svg_text(x + panel_w / 2, y0 + 306, "min cluster >= 50 rows", 11.5, "middle", False, "#888"))

# panel 4: PCA scatter
x = panel_x(3)
svg.append(svg_text(x + panel_w / 2, y0 + 24, titles[3], 15, "middle", True))
px0, py0, pw2, ph2 = x + 18, y0 + 42, panel_w - 36, 236
pxmin, pxmax = np.percentile(E.pca_x.values, [0.5, 99.5]); pymin, pymax = np.percentile(E.pca_y.values, [0.5, 99.5])
for j in range(3):                      # widen the mini panel so the ellipses fit inside
    m = ward_lab == j
    ep0, _ = ci_ellipse(E.pca_x.values[m], E.pca_y.values[m])
    if ep0 is not None:
        pxmin = min(pxmin, ep0[:, 0].min()); pxmax = max(pxmax, ep0[:, 0].max())
        pymin = min(pymin, ep0[:, 1].min()); pymax = max(pymax, ep0[:, 1].max())
_pdx, _pdy = 0.04 * (pxmax - pxmin), 0.04 * (pymax - pymin)
pxmin -= _pdx; pxmax += _pdx; pymin -= _pdy; pymax += _pdy
sxx = pw2 / max(pxmax - pxmin, 1e-9); syy = ph2 / max(pymax - pymin, 1e-9)
svg.append(svg_rect(px0, py0, pw2, ph2, fill="#fbfbfb", stroke="#ddd", sw=1))
for j in range(3):
    m = ward_lab == j
    xs = (E.pca_x.values[m] - pxmin) * sxx + px0
    ys = (E.pca_y.values[m] - pymin) * syy + py0
    ep, mu = ci_ellipse(xs, ys, n_pts=64)
    if ep is not None:
        svg.append(svg_poly(ep.tolist(), COL_HEX[j], COL_HEX[j], 1.6, 0.10))
    for a, b in zip(xs, ys):
        svg.append(svg_circle(a, b, 2.0, COL_HEX[j], 0.50))
    if mu is not None:
        svg.append(svg_circle(mu[0], mu[1], 3.2, "#ffffff", 0.95, COL_HEX[j], 1.6))
svg.append(svg_text(x + panel_w / 2, y0 + 296, "PC1 vs PC2 + 95% CI", 12.5, "middle", False, "#555"))
svg.append(svg_text(x + panel_w / 2, y0 + 316, "colored by Ward k=3", 11.5, "middle", False, "#888"))

# panel 5: mini radar + names
x = panel_x(4)
svg.append(svg_text(x + panel_w / 2, y0 + 24, titles[4], 15, "middle", True))
cxr, cyr, Rr = x + panel_w / 2, y0 + 122, 60
angr = [math.pi / 2 - 2 * math.pi * i / 10 for i in range(10)]
means = np.array([S[ward_lab == j].mean(0) for j in range(3)])
mx = means.max()
for gg in (0.5, 1.0):
    rr = Rr * gg
    svg.append(svg_poly([[cxr + rr * math.cos(a), cyr - rr * math.sin(a)] for a in angr], None, "#ddd", 1))
for a in angr:
    svg.append(f'<line x1="{cxr:.1f}" y1="{cyr:.1f}" x2="{cxr+Rr*math.cos(a):.1f}" y2="{cyr-Rr*math.sin(a):.1f}" stroke="#eee" stroke-width="1"/>')
for j in range(3):
    pts = [[cxr + Rr * means[j, i] / mx * math.cos(angr[i]), cyr - Rr * means[j, i] / mx * math.sin(angr[i])] for i in range(10)]
    svg.append(svg_poly(pts, COL_HEX[j], COL_HEX[j], 2, 0.25))
yy = y0 + 226
for j in range(3):
    svg.append(svg_circle(x + 26, yy, 6, COL_HEX[j]))
    svg.append(svg_text(x + 40, yy + 4, SHORT[ward_names[j]], 11.5, "start"))
    yy += 22

# arrows between panels
for i in range(4):
    axx = margin + (i + 1) * (panel_w + gap) - gap + 8
    ayy = y0 + panel_h / 2
    svg.append(f'<line x1="{axx:.1f}" y1="{ayy:.1f}" x2="{axx+gap-16:.1f}" y2="{ayy:.1f}" stroke="#888" stroke-width="2"/>')
    svg.append(f'<polygon points="{axx+gap-18:.1f},{ayy-5:.1f} {axx+gap-8:.1f},{ayy:.1f} {axx+gap-18:.1f},{ayy+5:.1f}" fill="#888"/>')

# ---- method comparison table (left) ----
svg.append(svg_text(515, 452, "Method Comparison (k = 3)", 19, "middle", True, "#111"))
cols = [("Method", 180, "left"), ("Silhouette", 120, "middle"), ("CH", 110, "middle"),
        ("DB", 100, "middle"), ("Min cluster", 130, "middle"), ("Median ARI", 130, "middle"),
        ("Stability", 120, "middle")]
tbl_w = sum(c[1] for c in cols)
tbl_x = 40
tbl_y, head_h, row_h = 476, 44, 42
xx = tbl_x
for name, w, al in cols:
    svg.append(svg_rect(xx, tbl_y, w, head_h, fill="#eceff1", stroke="#bbb", sw=1))
    svg.append(svg_text(xx + (w / 2 if al == "middle" else 12), tbl_y + head_h / 2 + 5, name, 14, "middle", True, "#222"))
    xx += w
for r_i, row in enumerate(comp):
    yy = tbl_y + head_h + r_i * row_h
    vals = [row["Method"], f"{row['Silhouette']:.3f}", f"{row['CH']:.1f}", f"{row['DB']:.3f}",
            str(row["MinCluster"]), f"{row['MedianARI']:.3f}", row["Stability"]]
    xx = tbl_x
    is_final = (row["Method"] == "Ward.D2")
    for (name, w, al), v in zip(cols, vals):
        svg.append(svg_rect(xx, yy, w, row_h, fill="#eaf2fb" if is_final else "#ffffff",
                            stroke="#bbb", sw=1))
        if name == "Method":
            svg.append(svg_text(xx + 12, yy + row_h / 2 + 5, v, 14, "start", True, METHOD_COL.get(v, "#222")))
        elif name == "Stability":
            fill = {"Stable": "#1e8449", "Moderate": "#b9770e", "Unstable": "#c0392b"}.get(v, "#222")
            svg.append(svg_text(xx + w / 2, yy + row_h / 2 + 5, v, 14, "middle", True, fill))
        else:
            svg.append(svg_text(xx + w / 2, yy + row_h / 2 + 5, v, 14, "middle", is_final, "#222"))
        xx += w
svg.append(svg_text(tbl_x, tbl_y + head_h + 3 * row_h + 34,
                    f"Final choice: Ward.D2, k = 3  (3 literature-aligned archetypes, median ARI 0.985).  "
                    f"K-means k=4 best silhouette {k4.Silhouette:.3f}, ARI "
                    f"{stab[(stab.Algorithm=='Kmeans') & (stab.k==4)].iloc[0].Median_ARI:.3f}.  "
                    "PAM unstable (min cluster 21).",
                    12.5, "start", False, "#555"))

# ---- ROC panel (right) ----
rx0, rx1, ry0, ry1 = 1080, 1320, 484, 724
svg.append(svg_text(1200, 452, "ROC - Win-Rate Score (k = 3)", 15, "middle", True, "#111"))
svg.append(svg_rect(rx0, ry0, rx1 - rx0, ry1 - ry0, fill="#fbfbfb", stroke="#ccc", sw=1))
svg.append(f'<line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry0}" stroke="#c8c8c8" stroke-width="1"/>')
for disp, wdt in [("PAM (k-medoids)", 1.5), ("K-means", 1.5), ("Ward.D2", 2.8)]:
    hexc = METHOD_COL[disp]
    sub = ROC[ROC.Method == disp].sort_values("FPR")
    pts = [(rx0 + f * (rx1 - rx0), ry1 - t * (ry1 - ry0)) for f, t in zip(sub.FPR.values, sub.TPR.values)]
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        svg.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{hexc}" stroke-width="{wdt}"/>')
    for ax, ay in pts:
        svg.append(svg_circle(ax, ay, 2.6, hexc))
svg.append(svg_text((rx0 + rx1) / 2, ry1 + 18, "FPR", 10, "middle", False, "#666"))
svg.append(svg_text(rx0 - 4, ry0 - 10, "TPR", 10, "end", False, "#666"))
ly2 = 500
for disp in ["Ward.D2", "K-means", "PAM (k-medoids)"]:
    hexc = METHOD_COL[disp]; a = AUC_OF[disp]
    svg.append(svg_circle(1345, ly2, 5, hexc))
    tag = "  (final choice)" if disp == "Ward.D2" else ""
    svg.append(svg_text(1358, ly2 + 4, f"{disp}  AUC {a:.3f}{tag}", 12.5, "start",
                        disp == "Ward.D2", hexc if disp == "Ward.D2" else "#333"))
    ly2 += 26
svg.append(svg_text(1200, 750, f"Final choice: {FINAL_CHOICE}", 13, "middle", True, "#1f5c96"))

# ---- paired head-to-head + reverse-causality section ----
N_DIFF = int(psum.games_diff_profile)
svg.append(svg_text(OW / 2, 798,
                    f"Head-to-head on the {N_DIFF} games where the two teams play different profiles",
                    19, "middle", True, "#111"))

pcols = [("Match-up", 235, "left"), ("record (W-L)", 145, "middle"),
         ("share of 1st", 120, "middle"), ("p (Holm)", 115, "middle"), ("verdict", 110, "middle")]
pt_x, pt_y, phead, prow = 40, 818, 36, 38
xx = pt_x
for name, w, al in pcols:
    svg.append(svg_rect(xx, pt_y, w, phead, fill="#eceff1", stroke="#bbb", sw=1))
    svg.append(svg_text(xx + (w / 2 if al == "middle" else 10), pt_y + phead / 2 + 5, name, 12.5,
                        "middle", True, "#222"))
    xx += w
for r_i, (pair, a, b) in enumerate([("Balanced vs No-Handoff", "Balanced", "No-Handoff"),
                                    ("Balanced vs No-Post-Up", "Balanced", "No-Post-Up"),
                                    ("No-Handoff vs No-Post-Up", "No-Handoff", "No-Post-Up")]):
    yy = pt_y + phead + r_i * prow
    wa, wb = mval(a, b), mval(b, a); g_ = wa + wb; ph = pholm(pair)
    vals = [pair, f"{wa} - {wb}", (f"{wa / g_ * 100:.1f}%" if g_ else "-"),
            f"{ph:.4f}", ("different" if ph < 0.05 else "no difference")]
    xx = pt_x
    for (name, w, al), v in zip(pcols, vals):
        svg.append(svg_rect(xx, yy, w, prow, fill="#ffffff", stroke="#bbb", sw=1))
        if name == "Match-up":
            svg.append(svg_text(xx + 10, yy + prow / 2 + 5, v, 12.5, "start", False, "#222"))
        elif name == "verdict":
            svg.append(svg_text(xx + w / 2, yy + prow / 2 + 5, v, 12.5, "middle",
                                v == "different", "#1e8449" if v == "different" else "#888"))
        else:
            svg.append(svg_text(xx + w / 2, yy + prow / 2 + 5, v, 12.5, "middle", False, "#222"))
        xx += w
svg.append(svg_text(pt_x, pt_y + phead + 3 * prow + 30,
                    f"Bowker symmetry test over all {N_DIFF} games: X2 = {psum.bowker_X2:.2f}, df = 3, "
                    f"p = {psum.bowker_p:.3f}.", 12, "start", False, "#555"))
svg.append(svg_text(pt_x, pt_y + phead + 3 * prow + 50,
                    f"Only No-Handoff vs Balanced separates; the {int(psum.games_same_profile)} same-profile games carry no information.",
                    12, "start", False, "#555"))

# right: does the edge survive close games?
by_base, by_top = 1000, 850
order = ["1-5 (close)", "6-10", "11-20", "21+ (blowout)"]
svg.append(svg_text(1230, 818, "No-Handoff win share vs Balanced, by final margin",
                    12.5, "middle", True, "#111"))
hbw = hb[(hb.matchup == "No-Handoff vs Balanced") & (hb.bucket.isin(order))]
for i, bk in enumerate(order):
    row = hbw[hbw.bucket == bk]
    if row.empty:
        continue
    sh = float(row.a_share.iloc[0]); n_ = int(row.games.iloc[0])
    xb = 920 + i * 155
    hgt = sh * (by_base - by_top)
    svg.append(svg_rect(xb, by_base - hgt, 100, hgt,
                        fill="#2980b9" if sh > 0.5 else "#bdc3c7", stroke="#7f8c8d", sw=1))
    svg.append(svg_text(xb + 50, by_base - hgt - 10, f"{sh * 100:.1f}%  (n={n_})", 11,
                        "middle", sh <= 0.5, "#333"))
    svg.append(svg_text(xb + 50, by_base + 18, bk.replace(" (close)", "").replace(" (blowout)", "+"),
                        11, "middle", False, "#555"))
    if i == 0:
        svg.append(svg_text(xb + 50, by_base + 36, "close games", 10, "middle", True, "#c0392b"))
svg.append(f'<line x1="900" y1="{by_base - 0.5 * (by_base - by_top):.1f}" x2="1520" '
           f'y2="{by_base - 0.5 * (by_base - by_top):.1f}" stroke="#999" stroke-width="1.5"/>')
svg.append(svg_text(1520, by_base - 0.5 * (by_base - by_top) - 8, "50% (chance)", 10.5,
                    "end", False, "#777"))
svg.append(f'<line x1="900" y1="{by_base}" x2="1520" y2="{by_base}" stroke="#bbb" stroke-width="1"/>')
gap_txt = " / ".join(f"{100 * float(rcs.loc[rcs.bucket == bk, 'gap'].iloc[0]):+.2f}"
                     for bk in order if not rcs.loc[rcs.bucket == bk].empty)
svg.append(svg_text(1230, 1052,
                    f"winner - loser Handoff-share gap (pp) in the same buckets: {gap_txt}", 11.5,
                    "middle", False, "#555"))
svg.append(svg_text(1230, 1074,
                    f"close games {100 * float(psum.close_gap):+.2f} pp (p = {psum.close_gap_p:.2f})  vs  "
                    f"blowouts {100 * float(rcs.gap.iloc[-1]):+.2f} pp (p = {float(rcs.gap_p_normal.iloc[-1]):.4f})",
                    11.5, "middle", False, "#555"))

# ---- final conclusion ----
svg.append(svg_rect(50, 1100, OW - 100, 44, fill="#f4f8fd", stroke="#2980b9", sw=1))
svg.append(svg_text(OW / 2, 1118,
                    f"Conclusion: unsupervised clustering of {len(S)} team-games on 10 tactic shares gives three stable "
                    "profiles - Balanced / No-Handoff / No-Post-Up (final choice Ward.D2, k = 3) -",
                    12.5, "middle", False, "#1f5c96"))
svg.append(svg_text(OW / 2, 1136,
                    "but their win-rate gap is a game-state effect, not a tactical cause: in the games decided by "
                    "<= 5 points the No-Handoff profile wins exactly 50%.",
                    12.5, "middle", False, "#1f5c96"))

svg.append(svg_text(OW / 2, OH - 16,
                    f"Input: {len(S)} team-game rows x 10 tactic shares (no win / score / possessions / home-away identity)",
                    12, "middle", False, "#999"))
svg.append("</svg>")
with open(os.path.join(OUT, "overview.svg"), "w", encoding="utf-8") as f:
    f.write("\n".join(svg))
print("[plot] wrote overview.svg", flush=True)
