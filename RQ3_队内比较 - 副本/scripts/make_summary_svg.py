# -*- coding: utf-8 -*-
"""RQ3 一页式汇总 SVG（可重复生成）：左 = 9 类战术效应，右 = 战术×位置矩阵，底 = 三条读法。"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

OUT = r"C:\Users\gyz20\Desktop\CBA\RQ3_队内比较"
C_POS, C_NEG, C_NS = "#C12E34", "#005EAA", "#1F2933"
INK, MUTE, BODY = "#1F2933", "#6B7280", "#3A3F4A"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Arial"],
    "axes.unicode_minus": True,
    "svg.fonttype": "path",
})

CN = {"Cut": "空切", "Isolation": "面框单打", "Pick & Roll Roll Man": "挡拆顺下",
      "Spot up": "定点接球", "Transitions": "转换进攻", "Handoff": "手递手",
      "Post up": "低位背打", "Off screen": "无球掩护", "Pick & Roll Ball Handler": "挡拆持球人"}

coef = pd.read_csv(os.path.join(OUT, "20_bayes_coefficients.csv"), encoding="utf-8-sig")
coef = coef[coef["战术"] != "Putbacks"].copy()
coef["sig"] = (coef["对比_2.5%"] > 0) | (coef["对比_97.5%"] < 0)
coef = coef.sort_values("对比_每SD").reset_index(drop=True)

zone = pd.read_csv(os.path.join(OUT, "27b_bayes_zone_centered.csv"), encoding="utf-8-sig")
order = list(coef["战术"])[::-1]
mat = zone.pivot(index="战术", columns="区域", values="相对平均").loc[order, ["basket", "mid", "three"]]
sig = zone.pivot(index="战术", columns="区域", values="显著").loc[order, ["basket", "mid", "three"]]

fig = plt.figure(figsize=(11.0, 7.7))

# ---------------------------------------------------------------- 页眉
fig.text(0.035, 0.958, "RQ3", fontsize=25, fontweight="bold", color=C_NEG, va="center")
fig.text(0.118, 0.958, "队内战术配置与分差：哪些打法真的换来了分数",
         fontsize=19, fontweight="bold", color=INK, va="center")
fig.text(0.035, 0.906,
         "2025–26 常规赛 401 场（802 条球队—场次）｜贝叶斯分层：控制双方球队实力、主客场与赛季平均战术习惯，"
         "只用同一支球队的场间波动识别",
         fontsize=9.0, color=MUTE, va="center")
fig.text(0.035, 0.872,
         "单位：分差变化（分）／队内 1 个标准差；括号为 95% 可信区间。十类占比之和恒为 100%，"
         "因此所有效应都是「此消彼长」的相对收益。",
         fontsize=9.0, color=MUTE, va="center")

# ---------------------------------------------------------------- 左：战术效应
axL = fig.add_axes([0.150, 0.345, 0.330, 0.440])
for y, r in coef.iterrows():
    v, lo, hi = r["对比_每SD"], r["对比_2.5%"], r["对比_97.5%"]
    s = bool(r["sig"])
    col = (C_POS if v > 0 else C_NEG) if s else C_NS
    axL.plot([lo, hi], [y, y], color=col, lw=1.8 if s else 1.3, solid_capstyle="round",
             zorder=2, alpha=0.95)
    axL.plot([0, v], [y, y], color=col, lw=0.7, alpha=0.40, zorder=1)
    axL.plot(v, y, "o", ms=7.4 if s else 6.0, mfc=col, mec="white", mew=1.0, zorder=3)
    xt = (hi + 0.12) if v >= 0 else (lo - 0.12)
    axL.text(xt, y, f"{v:+.2f}".replace("-", "−"), ha="left" if v >= 0 else "right", va="center",
             fontsize=8.6, family="Arial", color=col if s else MUTE,
             fontweight="bold" if s else "normal")

axL.axvline(0, color=INK, lw=1.0, zorder=1)
axL.set_yticks(range(len(coef)))
axL.set_yticklabels([CN[t] for t in coef["战术"]], fontsize=10.2, color=INK)
axL.set_ylim(-0.7, len(coef) - 0.25)
axL.set_xlim(-2.85, 3.0)
axL.set_xticks([-2, -1, 0, 1, 2])
axL.set_xlabel("分差变化（分 / 队内 1 SD）", fontsize=9.2, color=INK, labelpad=6)
axL.tick_params(axis="x", labelsize=8.4)
axL.tick_params(axis="y", length=0)
axL.grid(False)
axL.spines[["top", "right", "left"]].set_visible(False)

handles = [
    Line2D([], [], marker="o", ls="none", ms=6.2, mfc=C_POS, mec="white", mew=0.9, label="正向、CrI 不含 0"),
    Line2D([], [], marker="o", ls="none", ms=6.2, mfc=C_NEG, mec="white", mew=0.9, label="负向、CrI 不含 0"),
    Line2D([], [], marker="o", ls="none", ms=5.2, mfc=C_NS, mec="white", mew=0.9, label="方向未定"),
]
axL.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, -0.02), ncol=1,
           frameon=False, fontsize=7.4, handletextpad=0.35, labelspacing=0.32,
           borderaxespad=0.2)

fig.text(0.035, 0.838, "①　九类战术的队内效应（图 1a）", fontsize=11.8, fontweight="bold", color=INK)
fig.text(0.035, 0.812, "空切、面框单打为正；挡拆持球人、无球掩护为负；其余五项区间跨 0",
         fontsize=8.8, color=MUTE)

# ---------------------------------------------------------------- 右：战术×位置
axR = fig.add_axes([0.615, 0.345, 0.300, 0.400])
div = mpl.colors.LinearSegmentedColormap.from_list(
    "pal_div", [(0.0, 0.369, 0.667), (1, 1, 1), (0.757, 0.180, 0.204)])
im = axR.imshow(mat.to_numpy(float), cmap=div, vmin=-1.1, vmax=1.1, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat.iloc[i, j]
        axR.text(j, i, f"{v:.2f}".replace("-", "\u2212"), ha="center", va="center",
                 fontsize=7.8, family="Arial", color=INK,
                 fontweight="bold" if bool(sig.iloc[i, j]) else "normal")
        if bool(sig.iloc[i, j]):
            axR.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                    edgecolor=INK, lw=1.1, zorder=3))
axR.set_xticks(range(3))
axR.set_xticklabels(["篮下", "中距", "三分"], fontsize=9.4)
axR.set_yticks(range(len(order)))
axR.set_yticklabels([CN[t] for t in order], fontsize=8.4)
axR.tick_params(length=0)
axR.set_xticks(np.arange(-0.5, 3), minor=True)
axR.set_yticks(np.arange(-0.5, len(order)), minor=True)
axR.grid(which="minor", color="white", lw=1.0, linestyle="-")
axR.tick_params(which="minor", length=0)
axR.spines[["top", "right", "left", "bottom"]].set_visible(False)
cb = fig.colorbar(im, ax=axR, ticks=[-1, 0, 1], pad=0.04, fraction=0.05)
cb.set_label("相对偏移（分）", fontsize=8.0)
cb.ax.tick_params(labelsize=7.4)
cb.outline.set_visible(False)

fig.text(0.615, 0.838, "②　战术 × 终结位置（图 1b）", fontsize=11.8,
         fontweight="bold", color=INK)
fig.text(0.615, 0.812, "每支战术三格之和为 0；黑框 = 95% CrI 不含 0（30 格中 6 格）",
         fontsize=8.8, color=MUTE)

# ---------------------------------------------------------------- 底部三条读法
rows = [
    ("1", C_POS, "赚分的：空切、面框单打",
     "空切 +1.77、面框单打 +0.64 是效应最大的两项；九项中仅 4 项 CrI 不含 0（另两项为无球掩护、挡拆持球人）。"),
    ("2", C_NEG, "回吐的：持球挡拆、无球掩护",
     "挡拆持球人 −1.09、无球掩护 −0.88；低位 −0.39、手递手 −0.24 方向为负但未达显著。"),
    ("3", "#2B821D", "位置把话讲细：篮下 > 中距，顺下 > 外弹",
     "转换 篮下 +1.07 / 中距 −1.05；顺下 篮下 +0.48 / 外弹三分 −0.48；手递手三分 +0.43；"
     "低位中距 −0.52；其余 24 格不显著。"),
]
ys = [0.262, 0.182, 0.102]
for (num, col, head, body), y in zip(rows, ys):
    fig.text(0.035, y, num, fontsize=12, color=col, fontweight="bold", va="center")
    fig.text(0.062, y + 0.001, head, fontsize=11.2, fontweight="bold", color=INK, va="center")
    fig.text(0.062, y - 0.036, body, fontsize=9.0, color=BODY, va="center")

fig.text(0.035, 0.036,
         "注一：战术与比分同场测量，以上均为关联而非因果——「挡拆持球人为负」不能读成「少打挡拆就能赢」，"
         "更可能是落后方追分时的战术选择；位置块使 WAIC 下降 34.9，但 30 格中仅 6 格 CrI 不含 0，不应逐格解读。",
         fontsize=8.0, color=MUTE, va="bottom")
fig.text(0.035, 0.012,
         "注二：换一个时间窗重估，九个 δ* 只有 3 个在两半同号（空切、挡拆持球人显著；无球掩护同号不显著），"
         "20 个 ζ 只有 1 个两半同时显著——单格数值只作方向参考（详见论文 §9）。",
         fontsize=8.0, color=MUTE, va="bottom")

svg_path = os.path.join(OUT, "rq3_summary.svg")
png_path = os.path.join(OUT, "rq3_summary.png")
fig.savefig(svg_path, format="svg", bbox_inches="tight")
fig.savefig(png_path, dpi=300, bbox_inches="tight")
print("saved", svg_path)
print("saved", png_path)
