# -*- coding: utf-8 -*-
"""RQ2 三联图 v2：A 逐折 AUC（左上）、B rolling-origin 设计（右上）、C 配对 ΔAUC 森林图（下方通栏）。

v1 是三行竖排（7.0 in 宽）：A 被压成 7.0 × 1.2 的扁条，B 夹在中间，
C 的数值标签逐行锚在 CI 末端、右侧还留一大片空白。

v2 换成「上排两格 + 下排通栏」：
  - A、B 各占一半宽度，比例回到接近 3:2，图例收进面板内的空白带；
  - B 的测试场数 n 收成右侧一列（带表头），不再逐行浮在条形上；
  - C 拿到整幅宽度，8 组 CI 的数值对齐成一列（表格式），左标签不再和前两块抢边距。

字体/配色沿用 restyle_journal_figs.py（Arial、U+2212、600 dpi、图内无标题、红蓝绿三色 + 深灰）。
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
OUT = os.environ.get("CBA_RQ2B_OUT", os.path.join(BASE, "RQ2_赛前预测"))

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120, "savefig.dpi": 600, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial", "mathtext.bf": "Arial:bold",
})

F2 = pd.read_csv(os.path.join(OUT, "02_time_folds.csv"),
                 parse_dates=["训练开始", "训练结束", "测试开始", "测试结束"])
F4 = pd.read_csv(os.path.join(OUT, "04_time_fold_auc.csv"))
F6 = pd.read_csv(os.path.join(OUT, "06_paired_bootstrap_ci.csv"))

PALETTE = {"red": "#C12E34", "blue": "#0098D9", "green": "#2B821D",
           "yellow": "#E6B600", "purple": "#005EAA"}
TINT_BLUE, TINT_RED = "#D9EFF9", "#F7E0E1"
C_FS = {"S": PALETTE["red"], "A_lag": PALETTE["yellow"], "B_lag": PALETTE["blue"],
        "S+A_lag": PALETTE["green"], "S+B_lag": PALETTE["purple"],
        "S+A+B_lag": "#3A3F4A"}
FG, MUTED, GRID = "#3A3F4A", "#6B7280", "#ECEEF1"
C_SIG = PALETTE["red"]


def fmt(v, nd=3):
    return f"{v:+.{nd}f}".replace("-", "\u2212")


def civ(label, col):
    return float(F6[F6.对比 == label][col].iloc[0])


# ------------------------------------------------------------------ 版面（单位：英寸）
W, H = 7.1, 4.98
fig = plt.figure(figsize=(W, H))


def place(ax, left, bottom, width, height):
    """按英寸摆面板，省得反复换算 fraction。"""
    ax.set_position([left / W, bottom / H, width / W, height / H])


axA = fig.add_axes([0, 0, 0.2, 0.2]); place(axA, 0.62, 2.72, 2.80, 2.00)
axB = fig.add_axes([0, 0, 0.2, 0.2]); place(axB, 3.95, 2.72, 2.80, 2.00)
axC = fig.add_axes([0, 0, 0.2, 0.2]); place(axC, 2.00, 0.55, 3.10, 1.45)

# ------------------------------------------------------------------ A：逐折 AUC（L2）
FOLDS = list(range(1, 6))
SERIES = [("S", "o"), ("S+A_lag", "^"), ("S+B_lag", "s"), ("S+A+B_lag", "D")]
LAB = {"S": r"$S$", "S+A_lag": r"$S{+}A_{\mathrm{lag}}$",
       "S+B_lag": r"$S{+}B_{\mathrm{lag}}$",
       "S+A+B_lag": r"$S{+}A{+}B_{\mathrm{lag}}$"}


def fold_vals(fs):
    return [float(F4[(F4.折 == i) & (F4.学习器 == "L2") & (F4.特征集 == fs)]["AUC"].iloc[0])
            for i in FOLDS]


for fs, mk in SERIES:
    axA.plot(FOLDS, fold_vals(fs), marker=mk, color=C_FS[fs], lw=1.5, ms=4.0,
             mec="white", mew=0.5, label=LAB[fs], zorder=3)

axA.set_xlim(0.75, 5.25)
axA.set_ylim(0.60, 0.99)
axA.set_xticks(FOLDS)
axA.set_xticklabels([f"F{i}" for i in FOLDS], fontsize=6.8)
axA.set_yticks([0.60, 0.70, 0.80, 0.90])
axA.set_yticklabels(["0.60", "0.70", "0.80", "0.90"], fontsize=6.8)
axA.set_ylabel("Fold AUC (L2)", fontsize=7.5)
axA.set_xlabel("Time fold", fontsize=7.5)
axA.yaxis.grid(True, color=GRID, lw=0.6)
axA.xaxis.grid(False)
axA.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=6.2,
           ncol=2, handlelength=1.0, columnspacing=1.0, handletextpad=0.35,
           borderaxespad=0.25, labelspacing=0.28)

# ------------------------------------------------------------------ B：rolling-origin 设计
n = len(F2)
axB.set_ylim(-0.55, 5.05)
for i, r in F2.iterrows():
    y = n - 1 - i
    t0 = mdates.date2num(r["训练开始"])
    t1 = mdates.date2num(r["训练结束"]) + 0.5
    axB.barh(y, t1 - t0, left=t0, height=0.50, color=TINT_BLUE,
             edgecolor=PALETTE["blue"], lw=0.7, zorder=2)
    s0 = mdates.date2num(r["测试开始"])
    s1 = mdates.date2num(r["测试结束"]) + 0.5
    axB.barh(y, s1 - s0, left=s0, height=0.50, color=TINT_RED,
             edgecolor=PALETTE["red"], lw=0.7, zorder=3)

axB.set_yticks(range(n))
axB.set_yticklabels([f"F{i + 1}" for i in range(n)][::-1], fontsize=7.0)
axB.set_xticks([0, 1, 2, 3, 4])
axB.set_xticklabels([], fontsize=6.8)  # 占位：日期刻度单独设
axB.set_xticks([])
axB.set_xlabel("Game date", fontsize=7.5)
axB.spines["left"].set_visible(False)
axB.grid(False)
axB.tick_params(axis="y", length=0)
axB.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[12, 1, 2, 3, 4], bymonthday=1))
axB.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
axB.set_xlim(mdates.date2num(F2["训练开始"].min()) - 4,
             mdates.date2num(F2["测试结束"].max()) + 16)
axB.tick_params(axis="x", labelsize=6.8)

# 测试场数 n：右侧对齐成一列，不再逐行浮在条形上方
trans_B = blended_transform_factory(axB.transAxes, axB.transData)
for i, r in F2.iterrows():
    axB.text(0.995, n - 1 - i, f"{int(r['测试场数'])}", transform=trans_B,
             ha="right", va="center", fontsize=6.4, color=MUTED)
axB.plot([0.905, 0.905], [-0.35, n - 0.55], transform=trans_B, color="#E3E6EA",
         lw=0.6, clip_on=False, zorder=1)

axB.legend(handles=[Patch(fc=TINT_BLUE, ec=PALETTE["blue"], lw=0.7, label="Train window"),
                    Patch(fc=TINT_RED, ec=PALETTE["red"], lw=0.7, label="Test window")],
           loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=6.0,
           ncol=2, handlelength=1.0, columnspacing=0.9, handletextpad=0.35,
           borderaxespad=0.25)
axB.text(0.995, 1.0, "n", transform=axB.transAxes, ha="right", va="top",
         fontsize=6.4, color=MUTED)

# ------------------------------------------------------------------ C：配对 ΔAUC 森林图
ROWS = [
    (r"$S{+}A_{\mathrm{lag}}-S$", "S+A_lag - S"),
    (r"$S{+}B_{\mathrm{lag}}-S$", "S+B_lag - S"),
    (r"$S{+}A{+}B_{\mathrm{lag}}-S$", "S+A+B_lag - S"),
    (r"$B_{\mathrm{lag}}-A_{\mathrm{lag}}$", "B_lag - A_lag"),
]
m_ = len(ROWS)
trans_C = blended_transform_factory(axC.transAxes, axC.transData)

for i, (lab, key) in enumerate(ROWS):
    y = m_ - 1 - i
    dd, lo, hi = civ(key, "时间折均值差"), civ(key, "CI_2.5%"), civ(key, "CI_97.5%")
    sig = (lo > 0 or hi < 0)
    c_pt = C_SIG if sig else FG
    axC.plot([lo, hi], [y, y], color=c_pt, lw=1.5 if sig else 1.1,
             solid_capstyle="round", zorder=3)
    axC.scatter([dd], [y], s=20, color=c_pt, edgecolor="white", linewidth=0.6, zorder=4)
    axC.text(1.02, y, f"{fmt(dd)} [{fmt(lo)}, {fmt(hi)}]", transform=trans_C,
             ha="left", va="center", fontsize=6.1, color=c_pt)

axC.axhline(0.5, color="#E8EAED", lw=0.7, zorder=1)                  # 块内增量 / 块间对比 分组线
axC.axvline(0, color="#7A828C", lw=0.8, zorder=2)
axC.text(1.02, 1.0, "Δ AUC [95% CI]", transform=axC.transAxes, ha="left", va="bottom",
         fontsize=6.1, color=MUTED)

axC.set_xlim(-0.085, 0.118)
axC.set_xticks([-0.08, -0.04, 0.0, 0.04, 0.08])
axC.set_xticklabels(["\u22120.08", "\u22120.04", "0.00", "0.04", "0.08"], fontsize=6.6)
axC.set_ylim(-0.62, m_ - 0.38)
axC.set_yticks(list(range(m_)))
axC.set_yticklabels([r[0] for r in ROWS][::-1], fontsize=6.9)
axC.tick_params(axis="y", length=0)
axC.set_xlabel("Δ AUC", fontsize=7.5)
axC.grid(True, axis="x", color=GRID, lw=0.6)
axC.grid(False, axis="y")
axC.spines["left"].set_visible(False)

# ------------------------------------------------------------------ 面板字母
axA.text(-0.115, 1.005, "A", transform=axA.transAxes, fontsize=9.5,
         fontweight="bold", ha="left", va="bottom")
axB.text(-0.125, 1.005, "B", transform=axB.transAxes, fontsize=9.5,
         fontweight="bold", ha="left", va="bottom")
axC.text(-0.381, 1.0, "C", transform=axC.transAxes, fontsize=9.5,
         fontweight="bold", ha="left", va="bottom")


NOTE_TACTICS = (
    "Tactics: the 10 InStat play types (FREQ%). Before lagging, the ten shares are rescaled row-wise to sum to 100% (raw mean 92.4%; about 7.6% of possessions fall outside the ten), the same closure used in RQ1 and RQ3.\nRQ2 enters them as home−away differences, so the ten columns remain linearly dependent and L2 shrinkage is applied."
)
fig.text(0.0, -0.02, NOTE_TACTICS, ha="left", va="top",
         fontsize=4.6, color="#6B7280", linespacing=1.45)


def _norm_minus(fig_):
    from matplotlib.text import Text
    for t in fig_.findobj(Text):
        s = t.get_text()
        if "-" not in s:
            continue
        out = []
        for i, ch in enumerate(s):
            prev = s[i - 1] if i else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if (ch == "-" and nxt.isdigit()
                    and not (prev.isalnum() or prev in (".", "_"))):
                out.append("\u2212")
            else:
                out.append(ch)
        if "".join(out) != s:
            t.set_text("".join(out))


_norm_minus(fig)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig_rq2_combo.{ext}"))
plt.close(fig)
print("[fig] fig_rq2_combo.png / .pdf")
