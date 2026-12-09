# -*- coding: utf-8 -*-
"""重画 RQ2 的配对 ΔAUC 森林图：由 6 组扩到 8 组。

原图（restyle_journal_figs.py 的 fig_delta_forest）只画了 8 组配对中的 6 组，
漏掉的正是唯一区间不含 0 的 A_lag − S，以及 B_lag − A_lag。
本脚本沿用同一套版式（Arial、U+2212 负号、600 dpi、无图内标题），
只把行数补齐，并保持「vs S 在前、块间对比在后」的阅读顺序。

用法：python make_delta_forest8.py
输出：RQ2_赛前预测/delta_forest.png / .pdf（覆盖原图）
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
OUT = os.environ.get("CBA_RQ2B_OUT", os.path.join(BASE, "RQ2_赛前预测"))

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial",
    "mathtext.bf": "Arial:bold",
})

F6 = pd.read_csv(os.path.join(OUT, "06_paired_bootstrap_ci.csv"))
FG, ZERO = "#3A3F4A", "#5B616B"
C_SIG = "#C12E34"   # 区间不含 0 时用红色点线，与「唯一显著项」呼应


def fmt(v, nd=3):
    return f"{v:+.{nd}f}".replace("-", "\u2212")


def civ(label, col):
    return float(F6[F6.对比 == label][col].iloc[0])


# 从上到下：先「各特征集 vs S」，再「块与块之间」
ROWS = [
    (r"$A_{\mathrm{lag}}-S$", "A_lag - S"),
    (r"$S{+}A_{\mathrm{lag}}-S$", "S+A_lag - S"),
    (r"$S{+}B_{\mathrm{lag}}-S$", "S+B_lag - S"),
    (r"$S{+}A{+}B_{\mathrm{lag}}-S$", "S+A+B_lag - S"),
    (r"$B_{\mathrm{lag}}-A_{\mathrm{lag}}$", "B_lag - A_lag"),
    (r"$S{+}B_{\mathrm{lag}}-(S{+}A_{\mathrm{lag}})$", "S+B_lag - S+A_lag"),
    (r"$S{+}A{+}B_{\mathrm{lag}}-(S{+}A_{\mathrm{lag}})$", "S+A+B_lag - S+A_lag"),
    (r"$S{+}A{+}B_{\mathrm{lag}}-(S{+}B_{\mathrm{lag}})$", "S+A+B_lag - S+B_lag"),
]

n = len(ROWS)
fig, ax = plt.subplots(figsize=(4.9, 3.5))
for i, (lab, key) in enumerate(ROWS):
    y = n - 1 - i
    dd, lo, hi = civ(key, "时间折均值差"), civ(key, "CI_2.5%"), civ(key, "CI_97.5%")
    sig = (lo > 0 or hi < 0)
    c_pt = C_SIG if sig else FG
    ax.plot([lo, hi], [y, y], color=c_pt, lw=1.4 if sig else 1.1,
            solid_capstyle="round", zorder=2)
    ax.scatter([dd], [y], s=22, color=c_pt, edgecolor="white",
               linewidth=0.5, zorder=3)
    ax.text(hi + 0.004, y, f"{fmt(dd)} [{fmt(lo)}, {fmt(hi)}]",
            ha="left", va="center", fontsize=6.3, color=c_pt)

ax.axvline(0, color=ZERO, lw=0.8, zorder=1)
ax.set_xlim(-0.165, 0.235)
ax.set_xticks([-0.12, -0.08, -0.04, 0.0, 0.04, 0.08])
ax.set_ylim(-0.7, n - 0.3)
ax.set_yticks(list(range(n)))
ax.set_yticklabels([r[0] for r in ROWS][::-1], fontsize=7.0)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("\u0394 AUC", fontsize=8)
ax.grid(False)
ax.spines["left"].set_visible(False)

# 唯一显著项加一条淡色底纹，读者不必回到表里找
y_sig = n - 1
ax.axhspan(y_sig - 0.42, y_sig + 0.42, color="#F7E0E1", zorder=0)
ax.text(-0.162, y_sig + 0.44, "only 95% CI excluding 0", fontsize=6.0,
        color=C_SIG, ha="left", va="bottom")

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"delta_forest.{ext}"))
plt.close(fig)
print("[fig] delta_forest.png / .pdf  (8 rows)")
