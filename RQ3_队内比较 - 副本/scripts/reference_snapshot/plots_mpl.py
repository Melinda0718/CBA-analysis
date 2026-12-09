# -*- coding: utf-8 -*-
# 本文件由 scripts/export_snapshot.py 从 notebook 导出，**不要直接编辑**。
# 运行顺序：先跑 pipeline.py（生成 CSV），再跑本文件（生成 PNG/PDF/SVG）。

# %% [markdown]
# ## 11. 图（由落盘结果动态生成）
#
# | 图 | 内容 |
# |---|---|
# | `within_team_variation` | 队内 / 队间方差占比与 ICC |
# | `model_ladder` | 分组 CV R² 阶梯（含未正则与 Ridge 两版交互模型） |
# | `share_effects` | 1/9 组成对比（每 +1 队内 SD） |
# | `zone_heatmap` | 战术 × 位置：同一战术内部各区域的相对效应（收缩后） |
# | `calibration` | 胜负模型校准 |
# | `overview` | 一页总览 |

# %%
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

plt.rcParams.update({
    "font.family": "Arial", "font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 150,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
})

OUT = os.environ.get("CBA_RQ3_OUT", os.environ.get("CBA_RQ4_OUT", os.path.join(os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA"), "RQ3_队内比较")))
LAD = pd.read_csv(os.path.join(OUT, "02_model_ladder.csv"))
SHF = pd.read_csv(os.path.join(OUT, "03_margin_coefficients.csv"))
ZW = pd.read_csv(os.path.join(OUT, "12_zone_within.csv"))
ICC_T = pd.read_csv(os.path.join(OUT, "06_within_team_variation.csv"))
CALT = pd.read_csv(os.path.join(OUT, "09_calibration.csv"))
MECH = pd.read_csv(os.path.join(OUT, "05b_mechanism_cv.csv"))

SHORT = {"Transitions": "Transitions", "Pick & Roll Ball Handler": "PnR Ball Handler",
         "Isolation": "Isolation", "Post up": "Post up", "Spot up": "Spot up",
         "Off screen": "Off screen", "Handoff": "Handoff", "Cut": "Cut",
         "Pick & Roll Roll Man": "PnR Roll Man", "Putbacks": "Putbacks"}
EN = {"m0 双方FE+主客": "m0\nboth FE", "m1 +赛前实力": "m1\n+ strength",
      "m2 +自己占比": "m2\n+ own shares", "m3 +对手占比": "m3\n+ opp shares",
      "m4 +双侧占比": "m4\n+ both shares", "m5r +交互（Ridge）": "m5r\n+ interactions"}


def save(fig, name, exts=("png", "pdf")):
    for e in exts:
        fig.savefig(os.path.join(OUT, f"{name}.{e}"))
    plt.close(fig)
    print(f"[fig] {name}." + " / .".join(exts))


def fig_icc():
    d = ICC_T.sort_values("ICC")
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    y = np.arange(len(d))
    ax.barh(y, d["ICC"], height=0.55, color="#8e44ad", alpha=0.85)
    for yi, (icc, w) in enumerate(zip(d["ICC"], d["组内SD占比"])):
        ax.text(icc + 0.006, yi, f"ICC {icc:.2f} | within {w:.0%}", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[t] for t in d["战术"]])
    ax.set_xlim(0, 0.45)
    ax.set_xlabel("ICC (share of variance explained by team identity)")
    ax.set_title("Team identity explains little of game-to-game tactic variation", fontweight="bold")
    ax.grid(axis="y", visible=False)
    save(fig, "within_team_variation")


def fig_ladder():
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    x = np.arange(len(LAD))
    cols = ["#bdc3c7", "#95a5a6", "#e67e22", "#d35400", "#c0392b", "#7b241c"]
    ax.bar(x, LAD["CV_R2"], color=cols[:len(LAD)], edgecolor="white")
    for xi, v in zip(x, LAD["CV_R2"]):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([EN.get(m, m) for m in LAD["模型"]], fontsize=8)
    ax.set_ylabel("Out-of-sample R² (margin)"); ax.set_ylim(0, 0.60)
    cv_ols = float(MECH.loc[MECH.模型 == "占比+交互（OLS）", "CV_R2"].iloc[0])
    ax.text(0.02, 0.06, f"OLS interactions: CV R² = {cv_ols:+.3f} (overfits)",
            transform=ax.transAxes, fontsize=8.5, color="#b03a2e")
    ax.set_title("Model Ladder: shares add; interactions work only under shrinkage", fontweight="bold")
    ax.grid(axis="x", visible=False)
    fig.text(0.5, -0.05, "GroupKFold(5) by game; m5r ridge α chosen by inner grouped CV.",
             ha="center", fontsize=8.5, color="#666")
    save(fig, "model_ladder")


def fig_share_forest():
    d = SHF.sort_values("每SD")
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    y = np.arange(len(d))
    scale = d["每SD"] / d["对比_每pp"]
    ax.errorbar(d["每SD"], y, xerr=[d["每SD"] - d["CI_2.5%"] * scale,
                                    d["CI_97.5%"] * scale - d["每SD"]],
                fmt="o", ms=6, capsize=3, lw=1.4, color="#c0392b")
    ax.axvline(0, color="#444", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[t] for t in d["战术"]])
    ax.set_xlabel("Margin change per +1 within-team SD (points), 95% CI")
    ax.set_title("1/9 Compositional Contrasts: Own Tactic Shares", fontweight="bold")
    ax.grid(axis="y", visible=False)
    fig.text(0.5, -0.04, "Both-side FE + home + strength; SE clustered by game.",
             ha="center", fontsize=8.5, color="#666")
    save(fig, "share_effects")


def fig_zone_heatmap():
    own = ZW.pivot_table(index="战术", columns="区域", values="相对平均_每SD")
    order = ICC_T["战术"].tolist()
    own = own.reindex(order)[["basket", "mid", "three"]]
    vmax = float(np.nanmax(np.abs(own.to_numpy())))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(own.to_numpy(), cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(["basket", "mid", "three"])
    ax.set_yticks(range(len(order))); ax.set_yticklabels([SHORT[t] for t in order])
    ax.grid(False)
    for i in range(len(order)):
        for j in range(3):
            v = own.to_numpy()[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > vmax * 0.55 else "#222")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("points per +1 SD (within tactic deviation)")
    ax.set_title("Tactic × Location (ridge-shrunk, descriptive)", fontweight="bold")
    fig.text(0.5, -0.03, "Deviation from the tactic's own average; not a significance test.",
             ha="center", fontsize=8.5, color="#666")
    save(fig, "zone_heatmap")


def fig_calibration():
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    for name, col in [("m1 +赛前实力", "#7f8c8d"), ("m4 +双侧占比", "#c0392b")]:
        sub = CALT[CALT["模型"] == name]
        ax.plot(sub["预测概率均值"], sub["实际胜率"], "o-", color=col, lw=1.8, label=name.split()[0])
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1.2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted win probability"); ax.set_ylabel("Observed win rate")
    ax.set_title("Reliability (grouped 5-fold OOF)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "calibration")


def fig_overview():
    fig = plt.figure(figsize=(12.4, 7.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.5, 0.970, "RQ3 Within-team Association - Both-side FE, Shares and Location",
            ha="center", va="top", fontsize=15.5, fontweight="bold")
    ax.text(0.5, 0.930,
            "CBA 2025-26 | 802 team-games (401 games) | team FE + opponent FE + home + strength | SE clustered by game",
            ha="center", va="top", fontsize=9.3, color="#666")
    steps = [("1. Unit", "802 team-games\nown + opponent\n10 shares + 30 zones"),
             ("2. Controls", "team FE + opponent FE\nhome court\npre-game strength"),
             ("3. Inference", "cluster-robust SE\nby game (401)\nblock F tests"),
             ("4. Mechanism", "29 interactions\nridge / OLS contrast\nCV R² 0.501 → 0.520")]
    for i, (t, b) in enumerate(steps):
        x = 0.025 + i * 0.245
        ax.text(x + 0.108, 0.862, t, ha="center", va="center", fontsize=10, fontweight="bold",
                color="#1f5c96", bbox=dict(boxstyle="round,pad=0.42", fc="#fbfcfd", ec="#ccd6e0"))
        ax.text(x + 0.108, 0.795, b, ha="center", va="center", fontsize=8, color="#444", linespacing=1.35)

    ax.text(0.5, 0.718, "Results (margin model)", ha="center", fontsize=11.5, fontweight="bold")
    cols = ["Model", "R²", "CV R²", "CV AUC"]
    xs = [0.30, 0.55, 0.70, 0.85]
    for c, x in zip(cols, xs):
        ax.text(x, 0.678, c, ha="center", fontsize=9, fontweight="bold", color="#222")
    ax.plot([0.06, 0.95], [0.663, 0.663], color="#bbb", lw=1)
    for i, r in LAD.iterrows():
        yv = 0.624 - i * 0.040
        vals = [EN.get(r["模型"], r["模型"]).replace("\n", " "), f"{r['R2_insample']:.3f}",
                f"{r['CV_R2']:.3f}", "—" if pd.isna(r["CV_AUC"]) else f"{r['CV_AUC']:.3f}"]
        hl = r["模型"].startswith("m5r") or r["模型"].startswith("m4")
        if hl:
            ax.add_patch(plt.Rectangle((0.06, yv - 0.018), 0.89, 0.036, fc="#fdf3f2", ec="none", zorder=0))
        for k, (v, x) in enumerate(zip(vals, xs)):
            ax.text(x, yv, v, ha="center", fontsize=8.4,
                    fontweight="bold" if hl else "normal", color="#c0392b" if hl else "#222")

    cv_m4 = float(MECH.loc[MECH.模型 == "占比（m4）", "CV_R2"].iloc[0])
    cv_ols = float(MECH.loc[MECH.模型 == "占比+交互（OLS）", "CV_R2"].iloc[0])
    cv_ridge = float(MECH.loc[MECH.模型 == "占比+交互（Ridge）", "CV_R2"].iloc[0])
    kr = ["share block: F(9) = 6.75, p = 4.9e-09 (opponent block is its mirror)",
          "interaction block (in-sample): F(29) = 2.01, p = 1.7e-03",
          f"unpenalized interaction CV R² collapses ({cv_ols:+.3f}); ridge restores {cv_ridge:.3f}",
          f"ridge mechanism gain: CV R² {cv_m4:.3f} → {cv_ridge:.3f} (+{cv_ridge-cv_m4:.3f})",
          f"median ICC = {ICC_T.ICC.median():.2f} — within-team variation is sufficient"]
    ax.text(0.06, 0.360, "Key reads", fontsize=11, fontweight="bold")
    for k, s in enumerate(kr):
        ax.text(0.06, 0.320 - k * 0.044, "- " + s, fontsize=8.6, color="#333")
    ax.text(0.5, 0.022,
            "Boundary: tactics and margin measured in the same game — association only; reverse channel not ruled out.",
            ha="center", fontsize=8.4, color="#b03a2e")
    save(fig, "overview", exts=("svg", "pdf"))

# %%
fig_icc()
fig_ladder()
fig_share_forest()
fig_zone_heatmap()
fig_calibration()
fig_overview()
print("[done] 5 PNG/PDF + overview.svg/pdf")
