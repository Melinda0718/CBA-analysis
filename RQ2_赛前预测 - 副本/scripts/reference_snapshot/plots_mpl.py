# -*- coding: utf-8 -*-
# 本文件由 scripts/export_snapshot.py 从 notebook 导出，**不要直接编辑**。
# 运行顺序：先跑 pipeline.py（生成 CSV），再跑本文件（生成 PNG/PDF/SVG）。

# %% [markdown]
# ## 9. 图（全部由落盘结果动态生成；期刊版式：图内无标题，图题见本节图下）
#
# | 图 | 文件 | 内容 | 读法 |
# |---|---|---|---|
# | 图 1 | `design_fold_forest` | 主图：A 逐折 AUC + B Rolling-origin 设计 + C 配对 ΔAUC | 设计、轨迹、增量在一张图 |
# | 图 2 | `roc` | Pooled time-OOF ROC（L2） | 排序能力；图例为 pooled AUC |
# | 图 3 | `auc_dot` | 逐学习器的 time-fold mean AUC 点图 | 模型族检查；L2 为主 |
# | — | `overview` | 一页总览（流程图 + 主表 + 主图 + 结论） | 内部汇报用，不进期刊正文 |
#
# ★ 期刊版式约定：Arial、图中文字 6.5–8 pt、600 dpi（PNG）+ 矢量（PDF）、图内不放标题，
# 图题（中英双语）写在图下；色板为红/蓝/绿/黄/紫/青无障碍配色。

# %%
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

# §9 只读本文件夹已落盘的 CSV，不依赖 §1–§8 的变量：
# 单独跑这一节（或只重画图）不会重训模型，也不需要先跑前面的单元。
BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
OUT = os.environ.get("CBA_RQ2B_OUT", os.path.join(BASE, "RQ2_赛前预测"))
FS_NAMES = ["S", "A_lag", "B_lag", "S+A_lag", "S+B_lag", "S+A+B_lag"]
DELTA_MIN = 0.05     # 与 §0 的事前阈值一致；改这里必须同时改 §0

# 期刊版式：图中文字 6.5–8 pt（Arial），图内不放标题（图题见正文），600 dpi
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
    "axes.unicode_minus": False,
})

F2 = pd.read_csv(os.path.join(OUT, "02_time_folds.csv"),
                 parse_dates=["训练开始", "训练结束", "测试开始", "测试结束"])
F3 = pd.read_csv(os.path.join(OUT, "03_prospective_auc.csv"))
F4 = pd.read_csv(os.path.join(OUT, "04_time_fold_auc.csv"))
F6 = pd.read_csv(os.path.join(OUT, "06_paired_bootstrap_ci.csv"))
F8 = pd.read_csv(os.path.join(OUT, "08_time_oof_predictions.csv"), parse_dates=["date"])
F13 = pd.read_csv(os.path.join(OUT, "13_calibration.csv"))
F11B = pd.read_csv(os.path.join(OUT, "11b_fixed_penalty.csv"))
F10 = pd.read_csv(os.path.join(OUT, "10_sensitivity_history.csv"))
D = pd.read_csv(os.path.join(OUT, "00_design_matrix_lag.csv"))
ANC = pd.read_csv(os.path.join(OUT, "09_rq2a_anchor.csv")) if \
    os.path.exists(os.path.join(OUT, "09_rq2a_anchor.csv")) else None
BURN = int(F2["训练场数"].iloc[0])

# 无障碍调色板：红 / 蓝 / 绿 / 黄 / 紫 / 青（与 RQ2b 原有风格一致）
PALETTE = {"red": "#BC3C29", "blue": "#0072B5", "orange": "#E18727",
           "green": "#20854E", "purple": "#7876B1", "gray": "#6B7280"}
C_LEARN = {"L2": PALETTE["blue"], "XGBoost": PALETTE["orange"], "RF": PALETTE["purple"]}
C_FS = {"S": PALETTE["red"], "A_lag": PALETTE["purple"], "B_lag": PALETTE["gray"],
        "S+A_lag": PALETTE["blue"], "S+B_lag": PALETTE["green"],
        "S+A+B_lag": PALETTE["orange"]}
C_ANC = "#6B7280"
C_NEG = PALETTE["red"]
C_POS = PALETTE["green"]
C_THR = PALETTE["orange"]


def FS_auc(f, l="L2", col="时间折AUC均值"):
    return float(F3[(F3.特征集 == f) & (F3.学习器 == l)][col].iloc[0])


def CIV(label, col):
    return float(F6[F6.对比 == label][col].iloc[0])


def save(fig, name, exts=("png", "pdf")):
    try:  # notebook 内联显示；脚本里没有 get_ipython，自动跳过
        get_ipython  # noqa: F821
        from IPython.display import display
        display(fig)
    except Exception:
        pass
    for e in exts:
        fig.savefig(os.path.join(OUT, f"{name}.{e}"))
    plt.close(fig)
    print(f"[fig] {name}." + " / .".join(exts))

# %%
def fig_design_fold_forest():
    """图 1（期刊版式，图题见正文）：A 逐折 AUC + B Rolling-origin 设计 + C 配对 ΔAUC。"""
    C_S, C_A, C_B = PALETTE["red"], PALETTE["blue"], PALETTE["green"]
    C_AB = PALETTE["orange"]
    FG, ZERO, GRID = "#3A3F4A", "#5B616B", "#ECEEF1"

    def fold_vals(fs):
        return [float(F4[(F4.折 == i) & (F4.学习器 == "L2") & (F4.特征集 == fs)]["AUC"].iloc[0])
                for i in range(1, 6)]

    def civ(label, col):
        return float(F6[F6.对比 == label][col].iloc[0])

    n = len(F2)

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.45, 0.55], height_ratios=[1.1, 1.0],
                          left=0.06, right=0.985, top=0.97, bottom=0.10,
                          hspace=0.52, wspace=0.55)
    axA = fig.add_subplot(gs[0, 0])
    axC = fig.add_subplot(gs[0, 1])
    axB = fig.add_subplot(gs[1, :])

    for fs, color, mk in [("S", C_S, "o"), ("S+A_lag", C_A, "^"), ("S+B_lag", C_B, "s"), ("S+A+B_lag", C_AB, "D")]:
        axA.plot(range(1, 6), fold_vals(fs), marker=mk, color=color, lw=1.6, ms=4.0, label=fs)
    axA.set_xlim(0.8, 5.2)
    axA.set_ylim(0.60, 0.98)
    axA.set_xticks(range(1, 6))
    axA.set_xticklabels([f"F{i}" for i in range(1, 6)], fontsize=7)
    axA.set_yticks([0.60, 0.70, 0.80, 0.90])
    axA.set_ylabel("Fold AUC (L2)", fontsize=8)
    axA.yaxis.grid(True, color=GRID, lw=0.6)
    axA.xaxis.grid(False)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.legend(loc="upper left", frameon=False, fontsize=6.2, ncol=2,
               handlelength=1.1, columnspacing=0.7, handletextpad=0.35)
    axA.set_title("A", loc="left", fontsize=9.5, fontweight="bold", pad=4)

    rows = [(r"$S{+}A{+}B_{\mathrm{lag}}-S$", "S+A+B_lag - S"),
            (r"$S{+}A{+}B_{\mathrm{lag}}-(S{+}A_{\mathrm{lag}})$", "S+A+B_lag - S+A_lag"),
            (r"$S{+}A{+}B_{\mathrm{lag}}-(S{+}B_{\mathrm{lag}})$", "S+A+B_lag - S+B_lag"),
            (r"$S{+}B_{\mathrm{lag}}-S$", "S+B_lag - S"),
            (r"$S{+}A_{\mathrm{lag}}-S$", "S+A_lag - S"),
            (r"$S{+}B_{\mathrm{lag}}-(S{+}A_{\mathrm{lag}})$", "S+B_lag - S+A_lag")]
    for y, (lab, key) in zip([5, 4, 3, 2, 1, 0], rows):
        dd, lo, hi = civ(key, "时间折均值差"), civ(key, "CI_2.5%"), civ(key, "CI_97.5%")
        axC.plot([lo, hi], [y, y], color=FG, lw=1.2, solid_capstyle="round", zorder=2)
        axC.scatter([dd], [y], s=20, color=FG, edgecolor="white", linewidth=0.5, zorder=3)
        axC.text(hi + 0.005, y, f"{dd:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                 ha="left", va="center", fontsize=6.6)
    axC.axvline(0, color=ZERO, lw=0.8, zorder=1)
    axC.set_xlim(-0.09, 0.16)
    axC.set_xticks([-0.08, 0.0, 0.08])
    axC.set_ylim(-0.5, 5.5)
    axC.set_yticks([5, 4, 3, 2, 1, 0])
    axC.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    axC.tick_params(axis="y", length=0)
    axC.set_xlabel("Δ AUC", fontsize=8)
    axC.xaxis.grid(True, color=GRID, lw=0.6)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    axC.spines["left"].set_visible(False)
    axC.set_title("C", loc="left", fontsize=9.5, fontweight="bold", pad=4)

    for i, r in F2.iterrows():
        y = n - 1 - i
        t0 = mdates.date2num(r["训练开始"]); t1 = mdates.date2num(r["训练结束"]) + 0.5
        axB.barh(y, t1 - t0, left=t0, height=0.55, color="#DCE4F0", edgecolor=C_A, lw=0.8)
        s0 = mdates.date2num(r["测试开始"]); s1 = mdates.date2num(r["测试结束"]) + 0.5
        axB.barh(y, s1 - s0, left=s0, height=0.55, color="#F1D9DD", edgecolor=C_S, lw=0.8)
        axB.text(s0 + 1.0, y + 0.31, f"n={int(r['测试场数'])}", ha="left", va="bottom",
                 color=C_S, fontsize=6.8, fontweight="bold")
    axB.set_yticks(range(n))
    axB.set_yticklabels([f"F{i+1}" for i in range(n)][::-1], fontsize=7.2)
    axB.set_ylim(-0.6, n - 0.05)
    axB.set_xlabel("Game date", fontsize=8)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.spines["left"].set_visible(False)
    axB.tick_params(axis="y", length=0)
    axB.xaxis.set_major_locator(mdates.MonthLocator())
    axB.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axB.set_xlim(mdates.date2num(F2["训练开始"].min()) - 3,
                 mdates.date2num(F2["测试结束"].max()) + 4)
    axB.legend(handles=[Patch(fc="#DCE4F0", ec=C_A, lw=0.8, label="Train"),
                        Patch(fc="#F1D9DD", ec=C_S, lw=0.8, label="Test")],
               loc="upper right", frameon=False, fontsize=6.5, ncol=2,
               handlelength=1.2, columnspacing=1.0, handletextpad=0.4)
    axB.set_title("B", loc="left", fontsize=9.5, fontweight="bold", pad=4)

    save(fig, "design_fold_forest")

# %%
def fig_auc_dot():
    """图 3（期刊版式，图题见正文）：逐学习器的 time-fold mean AUC 点图。"""
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.80, bottom=0.19)
    xs = np.array([0.0, 1.25, 2.25, 3.25, 4.25, 5.25])
    xlab = [r"$S$", r"$A_{\mathrm{lag}}$", r"$B_{\mathrm{lag}}$",
            r"$S{+}A_{\mathrm{lag}}$", r"$S{+}B_{\mathrm{lag}}$",
            r"$S{+}A{+}B_{\mathrm{lag}}$"]
    for i, fs in enumerate(FS_NAMES):
        x = xs[i]
        ax.scatter(x - 0.12, FS_auc(fs, "XGBoost"), s=11, color="#8A8F98",
                   edgecolor="white", lw=0.4, zorder=3)
        ax.scatter(x + 0.12, FS_auc(fs, "RF"), s=11, color="#C3C7CC",
                   edgecolor="white", lw=0.4, zorder=3)
        ax.scatter(x, FS_auc(fs, "L2"), s=28, color=PALETTE["blue"],
                   edgecolor="white", lw=0.7, zorder=4)

    ax.axhline(FS_auc("S", "L2"), color=PALETTE["red"], ls="--", lw=0.8, alpha=0.8, zorder=1)
    ax.axvline(0.60, color="#C3C7CC", ls=":", lw=0.8, zorder=1)
    ax.text(-0.42, 0.810, f"S (L2) = {FS_auc('S', 'L2'):.3f}", fontsize=6,
            color=PALETTE["red"], ha="left", va="bottom")
    ax.text(0.02, 0.824, "strength-only", fontsize=5.8, color="#6B7280",
            ha="left", va="bottom")

    ax.set_ylim(0.70, 0.84)
    ax.set_yticks([0.70, 0.75, 0.80])
    ax.set_ylabel("Time-fold mean AUC", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels(xlab, fontsize=6.5)
    ax.set_xlim(-0.6, 5.75)
    ax.set_xlabel("Feature set", fontsize=7)
    ax.yaxis.grid(True, color="#ECEEF1", lw=0.6)
    ax.xaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [Line2D([], [], marker="o", ls="", color=PALETTE["blue"], ms=4.5, label="L2 (primary)"),
               Line2D([], [], marker="o", ls="", color="#8A8F98", ms=3, label="XGBoost"),
               Line2D([], [], marker="o", ls="", color="#C3C7CC", ms=3, label="RF"),
               Line2D([], [], color=PALETTE["red"], ls="--", lw=0.9, label="Strength-only")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=4, frameon=False, fontsize=5.8, handletextpad=0.4, columnspacing=0.9)
    save(fig, "auc_dot")

# %%
def fig_roc():
    """图 2（期刊版式，图题见正文）：pooled time-OOF ROC（L2）。"""
    C_AB = PALETTE["orange"]
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.97, bottom=0.14)

    d = F8[F8["time_fold"] > 0]
    for fs, color, lw, lab in [("S", PALETTE["red"], 1.9, "S"),
                               ("S+A_lag", PALETTE["blue"], 1.5, "S+A_lag"),
                               ("S+B_lag", PALETTE["green"], 1.5, "S+B_lag"),
                               ("S+A+B_lag", C_AB, 1.5, "S+A+B_lag")]:
        fpr, tpr, _ = roc_curve(d["y"], d[f"time_oof_L2_{fs}"])
        ax.plot(fpr, tpr, color=color, lw=lw,
                label=f"{lab} ({FS_auc(fs, 'L2', 'pooled_time_OOF_AUC'):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#C9CDD3", lw=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("False Positive Rate", fontsize=7.5)
    ax.set_ylabel("True Positive Rate", fontsize=7.5)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=6.5)
    ax.legend(loc="lower right", frameon=False, fontsize=6,
              handlelength=1.6, labelspacing=0.3)
    ax.grid(True, color="#ECEEF1", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "roc")

# %%
def fig_overview():
    """一页总览：流程图 + 主表 + 主图 + How to read + Final conclusion。"""
    fig = plt.figure(figsize=(12.4, 10.8))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.5, 0.975, "RQ2b Pre-game Prediction - Lagged Tactics under Rolling-origin CV",
            ha="center", va="top", fontsize=16.5, fontweight="bold")
    ax.text(0.5, 0.940,
            f"CBA regular season, {len(D)} games | home perspective | home win = {D.y.mean():.1%}"
            f" | burn-in {BURN} games | {len(F2)} time folds, "
            f"{int(F2['测试场数'].sum())} test games",
            ha="center", va="top", fontsize=10.2, color="#666")

    steps = [("1. Strict pre-game features",
              "S_pre + lag_A / lag_B\nonly date < game date\nno same-game columns"),
             ("2. Leakage audit",
              "brute-force recompute\nmax abs diff < 1e-15\ndate-block folds only"),
             ("3. Rolling-origin CV",
              "expanding window\ninner CV = time folds\nno random KFold"),
             ("4. Sensitivity + calibration",
              "prior k / window / folds\nfixed-C check\nreliability + ROC")]
    for i, (t, b) in enumerate(steps):
        x = 0.025 + i * 0.245
        ax.text(x + 0.108, 0.878, t, ha="center", va="center", fontsize=10.8,
                fontweight="bold", color=PALETTE["blue"],
                bbox=dict(boxstyle="round,pad=0.42", fc="#fbfcfd", ec="#ccd6e0"))
        ax.text(x + 0.108, 0.815, b, ha="center", va="center", fontsize=8.8, color="#444",
                linespacing=1.35)
        if i < 3:
            ax.annotate("", xy=(x + 0.243, 0.845), xytext=(x + 0.226, 0.845),
                        arrowprops=dict(arrowstyle="->", color="#8a97a5", lw=1.5))

    ax.text(0.5, 0.748, "Main results - mean AUC across 5 outer time folds", ha="center",
            fontsize=12.0, fontweight="bold")
    cols = ["Feature set", "dims", "L2 mean ± SD", "L2 pooled", "Δ vs S", "95% CI"]
    xs = [0.145, 0.285, 0.425, 0.560, 0.675, 0.845]
    for c, x in zip(cols, xs):
        ax.text(x, 0.712, c, ha="center", fontsize=9.6, fontweight="bold", color="#222")
    ax.plot([0.07, 0.945], [0.697, 0.697], color="#bbb", lw=1)

    ci_map = {"S": ("--", ""),
              "A_lag": (f"{CIV('A_lag - S', '时间折均值差'):+.3f}",
                        f"[{CIV('A_lag - S', 'CI_2.5%'):+.3f}, {CIV('A_lag - S', 'CI_97.5%'):+.3f}]"),
              "B_lag": (f"{FS_auc('B_lag') - FS_auc('S'):+.3f}", ""),
              "S+A_lag": (f"{CIV('S+A_lag - S', '时间折均值差'):+.3f}",
                          f"[{CIV('S+A_lag - S', 'CI_2.5%'):+.3f}, {CIV('S+A_lag - S', 'CI_97.5%'):+.3f}]"),
              "S+B_lag": (f"{CIV('S+B_lag - S', '时间折均值差'):+.3f}",
                          f"[{CIV('S+B_lag - S', 'CI_2.5%'):+.3f}, {CIV('S+B_lag - S', 'CI_97.5%'):+.3f}]"),
              "S+A+B_lag": (f"{CIV('S+A+B_lag - S', '时间折均值差'):+.3f}",
                            f"[{CIV('S+A+B_lag - S', 'CI_2.5%'):+.3f}, {CIV('S+A+B_lag - S', 'CI_97.5%'):+.3f}]")}
    for i, f in enumerate(FS_NAMES):
        yv = 0.662 - i * 0.0335
        hl = f == "S+A+B_lag"
        if hl:
            ax.add_patch(plt.Rectangle((0.065, yv - 0.018), 0.885, 0.030, fc="#E3F0E8", ec="none", zorder=0))
        vals = [f, str(int(F3[(F3.特征集 == f) & (F3.学习器 == "L2")]["维度"].iloc[0])),
                f"{FS_auc(f):.3f} ± {FS_auc(f, 'L2', '时间折AUC_SD'):.3f}",
                f"{FS_auc(f, 'L2', 'pooled_time_OOF_AUC'):.3f}",
                ci_map[f][0], ci_map[f][1]]
        for k, (v, x) in enumerate(zip(vals, xs)):
            ax.text(x, yv, v, ha="center", fontsize=9.0,
                    fontweight="bold" if (hl or k == 0) else "normal",
                    color=C_FS[f] if k == 0 else "#222")

    d_sb = CIV("S+B_lag - S", "时间折均值差")
    d_sa = CIV("S+A_lag - S", "时间折均值差")

    img = plt.imread(os.path.join(OUT, "design_fold_forest.png"))
    ax_img = fig.add_axes([0.03, 0.02, 0.65, 0.42])
    ax_img.imshow(img)
    ax_img.axis("off")

    ax.text(0.695, 0.435, "How to read", fontsize=11.0, fontweight="bold")
    ax.text(0.695, 0.400,
            "A: AUC within each held-out\ntime fold (F1–F5).",
            fontsize=8.3, color="#333", va="top", linespacing=1.35)
    ax.text(0.695, 0.360,
            "B: expanding train window (blue)\n+ held-out test window (pink).",
            fontsize=8.3, color="#333", va="top", linespacing=1.35)
    ax.text(0.695, 0.320,
            "S: strength-only baseline (S_pre);\nS+A / S+B / S+A+B add lagged tactics.",
            fontsize=8.3, color="#333", va="top", linespacing=1.35)
    ax.text(0.695, 0.280,
            "C: paired ΔAUC (time-fold mean),\n95% CI.",
            fontsize=8.3, color="#333", va="top", linespacing=1.35)
    ax.text(0.695, 0.232, "Final conclusion", fontsize=11.0, fontweight="bold")
    ax.text(0.695, 0.198,
            f"Strict pre-game lagged tactics do not\n"
            f"improve prediction over S ({FS_auc('S'):.3f}):\n"
            f"S+A = {FS_auc('S+A_lag'):.3f}, S+B = {FS_auc('S+B_lag'):.3f},\n"
            f"S+A+B = {FS_auc('S+A+B_lag'):.3f}.\n"
            f"No positive increment is stable:\n"
            f"all positive-increment CIs cross 0;\n"
            f"the only CI excluding 0 is\n"
            f"A_lag - S (negative).\n"
            f"Preset +{DELTA_MIN:.2f} is not met.",
            fontsize=8.5, color="#333", va="top", linespacing=1.40)

    save(fig, "overview", exts=("png", "svg", "pdf"))

# %%
fig_design_fold_forest()
fig_roc()
fig_auc_dot()
fig_overview()
print("[done] 3 PNG/PDF + overview.png/svg/pdf")

# %% [markdown]
# **图 1　滚动起点时间交叉验证设计与主要结果**　（A：L2 逐时间折 AUC；B：扩展训练窗（蓝）与留出测试窗（红）；C：配对 ΔAUC 及 95% bootstrap CI）
#
# *Figure 1. Rolling-origin time-CV design and main results. (A) Fold-level AUC of the primary L2 model across five outer time folds; (B) expanding training windows (blue) and held-out test windows (red), with test-set sizes; (C) paired ΔAUC (time-fold mean) with 95% bootstrap confidence intervals.*

# %% [markdown]
# **图 2　合并时间折外预测的 ROC 曲线（主模型 L2）**　（图例中数值为 pooled time-OOF AUC）
#
# *Figure 2. Pooled time-out-of-fold ROC curves for the primary L2 model. Legend values are pooled time-OOF AUCs.*

# %% [markdown]
# **图 3　各学习器的时间折平均 AUC**　（L2 为主模型；XGBoost、RF 为模型族对照；红色虚线 = 仅用赛前实力的基线）
#
# *Figure 3. Time-fold mean AUC by learner. L2 is the primary model; XGBoost and RF serve as model-family checks. Dashed line: strength-only baseline.*
