# -*- coding: utf-8 -*-
"""把 RQ2b notebook §9 的图统一为期刊版式：
- Arial（已是）+ 去掉图内标题（改为 notebook 正文中的中英双语图题）
- 期刊尺寸（图 1 通栏 7.0 in；图 2/3 单栏 ~3.5 in）、字号 6.5–8 pt、600 dpi PNG + 矢量 PDF
只重执行 §9 单元（只读 CSV，不重训模型），并把图嵌入 notebook 输出。
"""
import base64
import contextlib
import io
import os

import nbformat as nbf

NB_PATH = r"C:\Users\gyz20\Desktop\CBA\RQ2_赛前预测\CBA_RQ2_赛前预测主线.ipynb"

# ---------------------------------------------------------------- rcParams 单元（期刊字号/600dpi）
CELL_RCPARAMS = '''import os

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
BASE = os.environ.get("CBA_BASE", r"C:\\Users\\gyz20\\Desktop\\CBA")
OUT = os.environ.get("CBA_RQ2B_OUT", os.path.join(BASE, "RQ2_赛前预测"))
FS_NAMES = ["S", "A_lag", "B_lag", "S+A_lag", "S+B_lag"]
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
    # 负号统一 U+2212（长负号），与 RQ3 的 fig1–fig3 一致
    "axes.unicode_minus": True,
    # 数学标签也走 Arial，堵住 mathtext 默认退回 DejaVu 的口子；
    # 斜体位也指到 Arial 正体，保证 PDF 里只出现 ArialMT / Arial-BoldMT 两个字面
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial",
    "mathtext.bf": "Arial:bold",
})


def fmt(v, nd=3):
    """数值标签：正负号保留，负号用 U+2212，避免 ASCII 连字符的字宽不一致。"""
    return f"{v:+.{nd}f}".replace("-", "\\u2212")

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
ANC = pd.read_csv(os.path.join(OUT, "09_rq2a_anchor.csv")) if \\
    os.path.exists(os.path.join(OUT, "09_rq2a_anchor.csv")) else None
BURN = int(F2["训练场数"].iloc[0])

# 无障碍调色板：红 / 蓝 / 绿 / 黄 / 紫 / 青（与 RQ2b 原有风格一致）
PALETTE = {"red": "#C12E34", "blue": "#0098D9", "green": "#2B821D",
           "yellow": "#E6B600", "purple": "#005EAA", "teal": "#E6B600"}
# 无障碍色板（与 RQ3 共用）：红/黄/蓝/绿/紫，灰阶只作中性底
TINT_BLUE, TINT_RED = "#D9EFF9", "#F7E0E1"   # 蓝/红 15% 淡染，供区间条填充
C_LEARN = {"L2": PALETTE["blue"], "XGBoost": PALETTE["teal"], "RF": PALETTE["purple"]}
# Feature set 与色板一一对应（顺序即色板顺序）；第 6 个组合模型用中性深灰
C_FS = {"S": PALETTE["red"], "A_lag": PALETTE["yellow"], "B_lag": PALETTE["blue"],
        "S+A_lag": PALETTE["green"], "S+B_lag": PALETTE["purple"],
        "S+A+B_lag": "#3A3F4A"}
C_ANC = "#6b7a89"
C_NEG = PALETTE["red"]
C_POS = PALETTE["green"]
C_THR = PALETTE["yellow"]


def FS_auc(f, l="L2", col="时间折AUC均值"):
    return float(F3[(F3.特征集 == f) & (F3.学习器 == l)][col].iloc[0])


def CIV(label, col):
    return float(F6[F6.对比 == label][col].iloc[0])


def _norm_minus(fig):
    """把图内文本里的 ASCII 连字符负号换成 U+2212；日期 12-01、词内连字符不动。"""
    from matplotlib.text import Text
    for t_ in fig.findobj(Text):
        s = t_.get_text()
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
        ns = "".join(out)
        if ns != s:
            t_.set_text(ns)

# 战术口径脚注（2026-11-16）：十类占比不足 100%，共线仍在，所有图统一带
NOTE_TACTICS = (
    "Tactics: the 10 InStat play types (FREQ%). Before lagging, the ten shares are rescaled row-wise to sum to 100% (raw mean 92.4%; about 7.6% of possessions fall outside the ten), the same closure used in RQ1 and RQ3.\\\\nRQ2 enters them as home−away differences, so the ten columns remain linearly dependent and L2 shrinkage is applied."
)


def add_note(fig):
    fig.text(0.0, -0.02, NOTE_TACTICS, ha="left", va="top",
             fontsize=4.6, color="#6B7280", linespacing=1.45)


def save(fig, name, exts=("png", "pdf")):
    add_note(fig)
    _norm_minus(fig)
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
'''

# ---------------------------------------------------------------- 图 1：design + fold AUC + ΔAUC
CELL_FIG_MAIN = '''def fig_fold_auc():
    """图 1（拆分版）：L2 在四个特征集上的逐折 AUC。"""
    C_S, C_A, C_B = PALETTE["red"], PALETTE["blue"], PALETTE["green"]
    GRID = "#ECEEF1"

    def fold_vals(fs):
        return [float(F4[(F4.折 == i) & (F4.学习器 == "L2") & (F4.特征集 == fs)]["AUC"].iloc[0])
                for i in range(1, 6)]

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for fs, mk in [("S", "o"), ("S+A_lag", "^"), ("S+B_lag", "s"), ("S+A+B_lag", "D")]:
        ax.plot(range(1, 6), fold_vals(fs), marker=mk, color=C_FS[fs], lw=1.6, ms=4.0, label=fs)
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(0.60, 0.98)
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels([f"F{i}" for i in range(1, 6)], fontsize=7)
    ax.set_yticks([0.60, 0.70, 0.80, 0.90])
    ax.set_ylabel("Fold AUC (L2)", fontsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.xaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=False, fontsize=6.8,
              ncol=2, handlelength=1.1, columnspacing=1.2, handletextpad=0.35,
              borderaxespad=0.0, labelspacing=0.3)
    save(fig, "fold_auc")


def fig_design():
    """图 2（拆分版）：rolling-origin 的扩展训练窗与留出测试窗。"""
    C_S, C_A, C_B = PALETTE["red"], PALETTE["blue"], PALETTE["green"]
    n = len(F2)
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    for i, r in F2.iterrows():
        y = n - 1 - i
        t0 = mdates.date2num(r["训练开始"]); t1 = mdates.date2num(r["训练结束"]) + 0.5
        ax.barh(y, t1 - t0, left=t0, height=0.55, color=TINT_BLUE, edgecolor=C_A, lw=0.8)
        s0 = mdates.date2num(r["测试开始"]); s1 = mdates.date2num(r["测试结束"]) + 0.5
        ax.barh(y, s1 - s0, left=s0, height=0.55, color=TINT_RED, edgecolor=C_S, lw=0.8)
        ax.text(s0 + 1.0, y + 0.31, f"n={int(r['测试场数'])}", ha="left", va="bottom",
                color=C_S, fontsize=6.8, fontweight="bold")
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"F{i+1}" for i in range(n)][::-1], fontsize=7.2)
    ax.set_ylim(-0.6, n - 0.05)
    ax.set_xlabel("Game date", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_xlim(mdates.date2num(F2["训练开始"].min()) - 3,
                mdates.date2num(F2["测试结束"].max()) + 4)
    ax.legend(handles=[Patch(fc=TINT_BLUE, ec=C_A, lw=0.8, label="Train"),
                       Patch(fc=TINT_RED, ec=C_S, lw=0.8, label="Test")],
              loc="upper right", frameon=False, fontsize=6.8, ncol=2,
              handlelength=1.2, columnspacing=1.0, handletextpad=0.4)
    save(fig, "design")


def fig_delta_forest():
    """图 3（拆分版）：四组配对 ΔAUC 与 95% bootstrap CI。

    只留四行：三个「在 S 之上加块」的增量 + 一个「A 块 vs B 块」对比。
    A_lag − S 回答的是另一个问题（战术单用 vs 实力单用），不在这张图里，
    读数见正文表 2 注（它是唯一不含 0 的配对差）。
    """
    FG, ZERO = "#3A3F4A", "#5B616B"
    from matplotlib.transforms import blended_transform_factory

    def civ(label, col):
        return float(F6[F6.对比 == label][col].iloc[0])

    rows = [(r"$S{+}A_{\mathrm{lag}}-S$", "S+A_lag - S"),
            (r"$S{+}B_{\mathrm{lag}}-S$", "S+B_lag - S"),
            (r"$S{+}A{+}B_{\mathrm{lag}}-S$", "S+A+B_lag - S"),
            (r"$B_{\mathrm{lag}}-A_{\mathrm{lag}}$", "B_lag - A_lag")]
    fig = plt.figure(figsize=(4.6, 2.2))
    ax = fig.add_axes([0.30, 0.21, 0.37, 0.68])
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for i, (lab, key) in enumerate(rows):
        y = len(rows) - 1 - i
        dd, lo, hi = civ(key, "时间折均值差"), civ(key, "CI_2.5%"), civ(key, "CI_97.5%")
        c_pt = PALETTE["blue"] if (lo > 0 or hi < 0) else FG
        ax.plot([lo, hi], [y, y], color=c_pt, lw=1.2, solid_capstyle="round", zorder=3)
        ax.scatter([dd], [y], s=20, color=c_pt, edgecolor="white", linewidth=0.6, zorder=4)
        ax.text(1.03, y, f"{fmt(dd)} [{fmt(lo)}, {fmt(hi)}]", transform=trans,
                ha="left", va="center", fontsize=6.5, color=c_pt)
    ax.text(1.03, 1.0, "\u0394 AUC [95% CI]", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=6.2, color="#6B7280")
    ax.axhline(0.5, color="#E8EAED", lw=0.7, zorder=1)   # 块内增量 / 块间对比 分组线
    ax.axvline(0, color=ZERO, lw=0.8, zorder=2)
    ax.set_xlim(-0.09, 0.12)
    ax.set_xticks([-0.08, 0.0, 0.08])
    ax.set_xticklabels(["\u22120.08", "0.00", "0.08"], fontsize=6.5)
    ax.set_ylim(-0.55, len(rows) - 0.5)
    ax.set_yticks(list(range(len(rows))))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("\u0394 AUC", fontsize=8)
    ax.grid(True, axis="x", color="#ECEEF1", lw=0.6)
    ax.grid(False, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    save(fig, "delta_forest")
'''

# ---------------------------------------------------------------- 图 3：auc_dot
CELL_FIG_DOT = '''def fig_auc_dot():
    """图 3（期刊版式，图题见正文）：逐学习器的 time-fold mean AUC 点图。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.80, bottom=0.19)
    xs = np.array([0.0, 1.25, 2.25, 3.25, 4.25])
    xlab = [r"$S$", r"$A_{\\mathrm{lag}}$", r"$B_{\\mathrm{lag}}$",
            r"$S{+}A_{\\mathrm{lag}}$", r"$S{+}B_{\\mathrm{lag}}$"]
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
    ax.set_xlim(-0.6, 4.75)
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
'''

# ---------------------------------------------------------------- 图 2：ROC
CELL_FIG_ROC = '''def fig_roc():
    """图 2（期刊版式，图题见正文）：pooled time-OOF ROC（L2）。"""
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.97, bottom=0.14)

    d = F8[F8["time_fold"] > 0]
    for fs, lw in [("S", 1.9), ("S+A_lag", 1.5), ("S+B_lag", 1.5)]:
        fpr, tpr, _ = roc_curve(d["y"], d[f"time_oof_L2_{fs}"])
        ax.plot(fpr, tpr, color=C_FS[fs], lw=lw,
                label=f"{fs} ({FS_auc(fs, 'L2', 'pooled_time_OOF_AUC'):.3f})")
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
'''

# ---------------------------------------------------------------- 图题（正文，中英双语）
CAP_MAIN = """**图 1　逐时间折 AUC（主模型 L2）**　（四个赛前特征集；F1–F5 为五个外层时间折）

*Figure 1. Fold-level AUC of the primary L2 model across five outer time folds, for the four pre-game feature sets.*"""

CAP_DESIGN = """**图 2　Rolling-origin 时间交叉验证设计**　（蓝：扩展训练窗；红：留出测试窗；n 为测试场数）

*Figure 2. Rolling-origin design: expanding training windows (blue) and held-out test windows (red), with test-set sizes.*"""

CAP_FOREST = """**图 3　配对 ΔAUC（时间折均值）及 95% bootstrap CI**　（四组：三个特征集相对 S 的增量 + 一块间对比；四组区间全部跨 0）

*Figure 3. Paired ΔAUC (time-fold mean) with 95% bootstrap confidence intervals. Four contrasts: three feature sets relative to S, plus one between-block comparison; all four CIs include 0.*"""

CAP_ROC = """**图 4　合并时间折外预测的 ROC 曲线（主模型 L2）**　（图例中数值为 pooled time-OOF AUC）

*Figure 4. Pooled time-out-of-fold ROC curves for the primary L2 model. Legend values are pooled time-OOF AUCs.*"""

CAP_DOT = """**图 5　各学习器的时间折平均 AUC**　（L2 为主模型；XGBoost、RF 为模型族对照；红色虚线 = 仅用赛前实力的基线）

*Figure 5. Time-fold mean AUC by learner. L2 is the primary model; XGBoost and RF serve as model-family checks. Dashed line: strength-only baseline.*"""

# §9 开头说明更新
SEC9_MD = """## 9. 图（全部由落盘结果动态生成；期刊版式：图内无标题，图题见本节图下）

| 图 | 文件 | 内容 | 读法 |
|---|---|---|---|
| 图 1 | `fig_rq2_combo` | 主图：A 逐折 AUC + B Rolling-origin 设计 + C 配对 ΔAUC（四组） | 设计、轨迹、增量在一张图 |
| 图 2 | `roc` | Pooled time-OOF ROC（L2） | 排序能力；图例为 pooled AUC |
| 图 3 | `auc_dot` | 逐学习器的 time-fold mean AUC 点图 | 模型族检查；L2 为主 |
| — | `overview` | 一页总览（流程图 + 主表 + 主图 + 结论） | 内部汇报用，不进期刊正文 |

★ 期刊版式约定：Arial、图中文字 6.5–8 pt、600 dpi（PNG）+ 矢量（PDF）、图内不放标题，
图题（中英双语）写在图下；色板为红/蓝/绿/黄/紫/青无障碍配色。

★ 战术口径（每张图脚注同一句）：特征为 InStat 口径的 **10 类战术占比（FREQ%）**。十类合计
均值为 92.4%（中位 92.6%，P5–P95 87.1–97.5%），**并非 100%**，约 7.6% 的回合未归入这十类；
RQ2 的输入为主客差，十列行和 ≈0（|sum| ≤ 0.025），**共线性仍存在**，故主模型用 L2 收缩。"""



def _md_tables():
    """从落盘 CSV 生成两张 markdown 表（构建期渲染，写进 notebook）。"""
    import pandas as _pd
    _base = os.path.dirname(os.path.abspath(NB_PATH))
    F3 = _pd.read_csv(os.path.join(_base, "03_prospective_auc.csv"))
    F6 = _pd.read_csv(os.path.join(_base, "06_paired_bootstrap_ci.csv"))
    LEARN = ["L2", "XGBoost", "RF"]
    SETS = ["S", "A_lag", "B_lag", "S+A_lag", "S+B_lag", "S+A+B_lag"]
    head = "| 特征集 | 维度 | " + " | ".join(LEARN) + " |\n|---|---:|" + "---:|" * len(LEARN)
    body = []
    for fs in SETS:
        sub = F3[F3["特征集"] == fs]
        dim = int(sub["维度"].iloc[0]) if len(sub) else ""
        cells = []
        for ln in LEARN:
            r = sub[sub["学习器"] == ln]
            cells.append(f"{float(r['时间折AUC均值'].iloc[0]):.3f}" if len(r) else "—")
        body.append(f"| {fs} | {dim} | " + " | ".join(cells) + " |")
    tab1 = ("**表 1　时间折平均 AUC（6 个赛前特征集 × 3 个学习器）**\n\n"
            + head + "\n" + "\n".join(body) + "\n\n"
            "*Table 1. Time-fold mean AUC by feature set and learner.*")

    rows = [("S+A+B_lag − S", "S+A+B_lag - S"),
            ("S+A+B_lag − (S+A_lag)", "S+A+B_lag - S+A_lag"),
            ("S+A+B_lag − (S+B_lag)", "S+A+B_lag - S+B_lag"),
            ("S+B_lag − S", "S+B_lag - S"),
            ("S+A_lag − S", "S+A_lag - S"),
            ("S+B_lag − (S+A_lag)", "S+B_lag - S+A_lag")]
    body = []
    for lab, key in rows:
        r = F6[F6["对比"] == key].iloc[0]
        d, lo, hi = r["时间折均值差"], r["CI_2.5%"], r["CI_97.5%"]
        flag = "是" if (lo > 0 or hi < 0) else "否"
        body.append(f"| {lab} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {flag} |")
    tab2 = ("**表 2　配对 ΔAUC（时间折均值）与 95% bootstrap CI**\n\n"
            "| 对比 | ΔAUC | 95% CI | 区间不含 0 |\n|---|---:|---:|:---:|\n"
            + "\n".join(body) + "\n\n"
            "*Table 2. Paired ΔAUC (time-fold mean) with 95% bootstrap confidence intervals.*\\n\\n"
            "注：A_lag 与 B_lag 为 InStat 口径的 10 类战术占比（FREQ%），十类合计均值 92.4%"
            "（中位 92.6%），并非 100%；输入取主客差后十列行和 ≈0，共线仍存在，主模型用 L2 收缩。")
    return tab1, tab2


def main():
    nb = nbf.read(NB_PATH, as_version=4)
    # 先清掉上一次运行插入的图题，否则重复运行会叠加
    nb.cells = [c for c in nb.cells
                if not (c.cell_type == "markdown"
                        and (c.source.startswith("**图 ") or c.source.startswith("**表 ")))]
    by_id = {c.get("id"): (i, c) for i, c in enumerate(nb.cells)}

    def replace_cell(cid, src):
        i, c = by_id[cid]
        assert c.cell_type == "code", cid
        c.source = src
        c.outputs = []

    replace_cell("d2261eca", CELL_RCPARAMS)
    replace_cell("25427f00", CELL_FIG_MAIN)
    replace_cell("ac669af9", CELL_FIG_DOT)
    replace_cell("71af61b1", CELL_FIG_ROC)
    by_id["97de0fda"][1].source = SEC9_MD

    # ---- 只执行 §9 单元：rcParams → 4 个图函数定义 → 调用 ----
    import matplotlib.pyplot as plt

    ns = {"__name__": "__main__"}
    captured = []          # (name, png_bytes)
    real_close = plt.close

    def fake_close(fig=None):
        nums = [fig.number] if fig is not None else plt.get_fignums()
        for n_ in nums:
            f = plt.figure(n_)
            bio = io.BytesIO()
            f.savefig(bio, format="png", dpi=150)
            captured.append(bio.getvalue())
        real_close(fig)

    plt.close = fake_close
    order = ["fold_auc", "design", "delta_forest", "roc", "auc_dot", "overview"]
    call_idx, call_cell = by_id["8ba43709"]
    call_cell.source = ("fig_fold_auc()\nfig_design()\nfig_delta_forest()\n"
                        "fig_roc()\nfig_auc_dot()\nfig_overview()\n"
                        'print("[done] 6 张图")')
    rc_idx = by_id["d2261eca"][0]
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            for c in nb.cells[rc_idx:call_idx + 1]:
                if c.cell_type != "code":
                    continue
                exec(compile(c.source, "<cell>", "exec"), ns)
        stdout_text = buf.getvalue()
    finally:
        plt.close = real_close

    assert len(captured) == 6, f"应捕获 6 张图，实际 {len(captured)}"
    outputs = []
    for name, png in zip(order, captured):
        outputs.append(nbf.v4.new_output(
            "display_data",
            data={"image/png": base64.b64encode(png).decode("ascii"),
                  "text/plain": f"<Figure: {name}>"}))
        outputs.append(nbf.v4.new_output("stream", name="stdout",
                                         text=f"[fig] {name}.png / .pdf\n"))
    outputs.append(nbf.v4.new_output("stream", name="stdout",
                                     text="[done] 6 张图（PNG 600dpi + PDF）\n"))
    call_cell.outputs = outputs

    # ---- 在调用单元后插入图题 ----
    _t1, _t2 = _md_tables()
    for _off, _src in enumerate([_t1, _t2], start=1):
        nb.cells.insert(call_idx + _off, nbf.v4.new_markdown_cell(_src))

    caps = [nbf.v4.new_markdown_cell(CAP_MAIN), nbf.v4.new_markdown_cell(CAP_DESIGN),
            nbf.v4.new_markdown_cell(CAP_FOREST), nbf.v4.new_markdown_cell(CAP_ROC),
            nbf.v4.new_markdown_cell(CAP_DOT)]
    for off, cap in enumerate(caps, start=3):
        nb.cells.insert(call_idx + off, cap)

    nbf.write(nb, NB_PATH)
    print("written:", NB_PATH)
    print("figures:", ", ".join(order))
    print("--- §9 stdout ---")
    print(stdout_text)


if __name__ == "__main__":
    main()
