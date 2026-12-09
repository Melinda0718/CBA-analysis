# -*- coding: utf-8 -*-
"""RQ3 组合图（v2，2×2）：A δ* 分半稳定性、B 八种切分的样本外 R²、
C ζ 分半稳定性（篮下）、D ζ 分半稳定性（中距）。

v1 是三行竖排（7.4 × 10.4 in），A 被拉成很宽的一条，B 的两个分区挤在一行、
C 的横条又长又空，整张图比一页纸还高，进正文要被缩到 8.9 in。

v2 改成 2×2：四个面板各自拿到接近 3:2 的比例；ζ 的两个分区放在同一行（C/D）；
图例收成两行放在最底部；统一 9 类战术（二次进攻作参照类，不进图，见表 3/表 4）。

数据源：41_coef_drift.csv（δ* 三次估计）、43_mix_drift.csv + 34_bayes_mix_coefficients.csv
（ζ 三次估计）、40_transfer_metrics.csv（样本外 R²）。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
OUT = os.environ.get("CBA_RQ3_OUT", os.path.join(BASE, "RQ3_队内比较"))

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5,
    "axes.grid": False, "axes.axisbelow": True,
    "figure.dpi": 120, "savefig.dpi": 600, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial", "mathtext.bf": "Arial:bold",
})

FG, C_RED, C_BLUE, GREY, LINK = "#3A3F4A", "#C12E34", "#005EAA", "#B0B4BA", "#B8BDC4"
EN = {"Transitions": "Transitions", "Pick & Roll Ball Handler": "PnR Ball Handler",
      "Isolation": "Isolation", "Post up": "Post Up", "Spot up": "Spot Up",
      "Off screen": "Off Screen", "Handoff": "Handoff", "Cut": "Cut",
      "Pick & Roll Roll Man": "PnR Roll Man", "Putbacks": "Putbacks"}
REF = "Putbacks"          # 参照类：无独立 δ*，不进图

dr = pd.read_csv(os.path.join(OUT, "41_coef_drift.csv"), encoding="utf-8-sig")
mz = pd.read_csv(os.path.join(OUT, "43_mix_drift.csv"), encoding="utf-8-sig")
mix = pd.read_csv(os.path.join(OUT, "34_bayes_mix_coefficients.csv"), encoding="utf-8-sig")
met = pd.read_csv(os.path.join(OUT, "40_transfer_metrics.csv"), encoding="utf-8-sig")

W, H = 8.4, 6.15
fig = plt.figure(figsize=(W, H))


def place(ax, left, bottom, width, height):
    ax.set_position([left / W, bottom / H, width / W, height / H])


def half_rows(ax, labels, v0, v1, v1lo, v1hi, v2, v2lo, v2hi, off, ms1, ms2, fs_lab, rings=True):
    """一栏「前半季 ▲ / 后半季 ● / 全样本 ｜」的对照；符号翻转用虚线连。"""
    n = len(labels)
    for yi in range(n):
        yp = n - 1 - yi
        sig2 = (v2lo[yi] > 0) or (v2hi[yi] < 0)
        sig1 = (v1lo[yi] > 0) or (v1hi[yi] < 0)
        col2 = (C_RED if v2[yi] > 0 else C_BLUE) if sig2 else FG
        rev = np.sign(v1[yi]) != np.sign(v2[yi])
        ax.plot([v1[yi], v2[yi]], [yp + off, yp - off], color=LINK, lw=1.0,
                ls=(0, (4, 3)) if rev else "-", zorder=1)
        ax.plot(v0[yi], yp, marker="|", ms=8, mew=1.7, color="#1F2933", zorder=4)
        ax.plot(v1[yi], yp + off, "^", ms=ms1, mfc="none", mec=GREY, mew=1.0, zorder=3)
        ax.plot(v2[yi], yp - off, "o", ms=ms2, mfc=col2, mec="white", mew=0.7, zorder=3)
        if rings and sig1 and sig2:
            ax.plot(v2[yi], yp - off, "o", ms=ms2 + 3.2, mfc="none", mec=col2, mew=0.9, zorder=5)
    ax.axvline(0, color="#1F2933", lw=0.9, zorder=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels[::-1], fontsize=fs_lab)
    ax.set_ylim(-0.8, n - 0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def letter(ax, s, dx=-0.03, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            ha="left", va="bottom")


# ---------------------------------------------------------------- A：δ* 三次估计
axA = fig.add_axes([0, 0, 0.2, 0.2])
place(axA, 1.10, 3.62, 2.40, 2.28)
# 十类全画：Putbacks 作为参照类，只有全样本 1/9 反推值，没有前后半季估计
_b = pd.read_csv(os.path.join(OUT, "20_bayes_coefficients.csv"), encoding="utf-8-sig")
_refv = float(_b.loc[_b["战术"] == REF, "对比_每SD"].iloc[0])
_ref_row = {c: np.nan for c in dr.columns}
_ref_row.update({"战术": REF, "全样本": _refv})
drv = pd.concat([dr[dr["战术"] != REF], pd.DataFrame([_ref_row])], ignore_index=True)
order = np.argsort(drv["全样本"].to_numpy())[::-1]
half_rows(
    axA,
    [EN[t] + ("*" if t == REF else "") for t in drv["战术"].to_numpy()[order]],
    drv["全样本"].to_numpy()[order],
    drv["前半季"].to_numpy()[order], drv["前半季_2.5"].to_numpy()[order], drv["前半季_97.5"].to_numpy()[order],
    drv["后半季"].to_numpy()[order], drv["后半季_2.5"].to_numpy()[order], drv["后半季_97.5"].to_numpy()[order],
    off=0.15, ms1=6.2, ms2=5.0, fs_lab=7.2)
axA.set_xlim(-2.1, 2.1)
axA.set_xticks([-2, -1, 0, 1, 2])
axA.set_xlabel(r"$\delta^{*}$ (points per +1 within-team SD)", labelpad=2, fontsize=7.5)
_d9 = drv[drv["战术"] != REF]
d1, d2 = _d9["前半季"].to_numpy(), _d9["后半季"].to_numpy()
r_d = float(np.corrcoef(d1, d2)[0, 1])

axA.text(0.985, 0.035, f"r = {r_d:.2f} \u00b7 sign {int(round(float(np.mean(np.sign(d1) == np.sign(d2))) * len(d1)))}/{len(d1)}",
         transform=axA.transAxes, ha="right", va="bottom", fontsize=6.4, color="#6B7280")
letter(axA, "A")

# ---------------------------------------------------------------- B：样本外 R²
axB = fig.add_axes([0, 0, 0.2, 0.2])
place(axB, 5.15, 3.72, 2.25, 2.18)
R2_IN = 0.612


def _en(s):
    if s.startswith("前半季"):
        return "Half split (1st \u2192 2nd)"
    if s.startswith("留队法"):
        return "Leave-5-out #" + s.split("#")[1].split("（")[0].strip()
    if s.startswith("逐月"):
        return "Rolling " + s.split("：")[1]
    return s


val = met["R2"].to_numpy()
yy = np.arange(len(val))[::-1]
axB.hlines(yy, 0, val, color="#D6D9DD", lw=0.9, zorder=1)
axB.plot(val, yy, "o", ms=4.8, mfc=C_RED, mec="white", mew=0.8, ls="none", zorder=3)
for yv, v in zip(yy, val):
    axB.text(v + 0.012, yv, f"{v:.3f}", va="center", ha="left", fontsize=6.4, color="#6B7280",
         bbox=dict(fc="white", ec="none", pad=0.5))
axB.axvline(R2_IN, color=FG, lw=1.0, ls=(0, (4, 3)), zorder=2)
axB.text(R2_IN - 0.015, yy[0] + 0.75, f"in-sample {R2_IN:.2f}", ha="right", va="center",
         fontsize=6.2, color=FG)
axB.set_yticks(yy)
axB.set_yticklabels([_en(s) for s in met["切分"]], fontsize=6.9)
axB.set_ylim(-0.6, len(val) - 0.05)
axB.set_xlim(0, 0.70)
axB.set_xticks([0, 0.2, 0.4, 0.6])
axB.set_xticklabels(["0", "0.2", "0.4", "0.6"], fontsize=7.0)
axB.set_xlabel("Out-of-sample R\u00b2", fontsize=7.5, labelpad=2)
axB.spines[["top", "right", "left"]].set_visible(False)
axB.tick_params(axis="y", length=0)
letter(axB, "B")

# ---------------------------------------------------------------- C / D / E：ζ（战术×三区）
zf_map = {(r["战术"], r["区域"]): r["后验均值_每SD"] for _, r in mix.iterrows()}
names = [EN[u.split(" · ")[0]] for u in mz["单元"]]
keys = [u.split(" · ")[0] for u in mz["单元"]]
zones = [u.split(" · ")[1] for u in mz["单元"]]
zf = np.array([zf_map.get((k, z), np.nan) for k, z in zip(keys, zones)])
z1, z1lo, z1hi = mz["前半季"].to_numpy(), mz["前半季_2.5"].to_numpy(), mz["前半季_97.5"].to_numpy()
z2, z2lo, z2hi = mz["后半季"].to_numpy(), mz["后半季_2.5"].to_numpy(), mz["后半季_97.5"].to_numpy()

idx = {(keys[k], zones[k]): k for k in range(len(names))}
_base = [k for k in range(len(names)) if zones[k] == "basket"]
_base.sort(key=lambda k: -zf[k])                 # 三栏共用行序：按篮下 ζ 降序
tac_order = [keys[k] for k in _base]
labels = [names[k] for k in _base]
kR = np.array([idx[(t, "basket")] for t in tac_order])
kM = np.array([idx[(t, "mid")] for t in tac_order])
OFF3 = 0.14

axC = fig.add_axes([0, 0, 0.2, 0.2])
axD = fig.add_axes([0, 0, 0.2, 0.2])
axE = fig.add_axes([0, 0, 0.2, 0.2])
place(axC, 1.62, 0.78, 1.85, 2.15)
place(axD, 3.78, 0.78, 1.85, 2.15)
place(axE, 5.94, 0.78, 1.85, 2.15)

half_rows(axC, labels, zf[kR], z1[kR], z1lo[kR], z1hi[kR], z2[kR], z2lo[kR], z2hi[kR],
          off=OFF3, ms1=5.6, ms2=4.6, fs_lab=7.0)
half_rows(axD, labels, zf[kM], z1[kM], z1lo[kM], z1hi[kM], z2[kM], z2lo[kM], z2hi[kM],
          off=OFF3, ms1=5.6, ms2=4.6, fs_lab=7.0)

# E：三分区是 mix 模型的参照区，ζ(3PT) = −(ζ_rim + ζ_mid)，区间按端点相加做一阶近似
e0 = -(zf[kR] + zf[kM])
e1, e1lo, e1hi = -(z1[kR] + z1[kM]), -(z1lo[kR] + z1lo[kM]), -(z1hi[kR] + z1hi[kM])
e2, e2lo, e2hi = -(z2[kR] + z2[kM]), -(z2lo[kR] + z2lo[kM]), -(z2hi[kR] + z2hi[kM])
axE.set_facecolor("#F5F6F8")
half_rows(axE, labels, e0, e1, e1lo, e1hi, e2, e2lo, e2hi,
          off=OFF3, ms1=5.6, ms2=4.6, fs_lab=7.0, rings=False)

for ax, title, xl, xt in [(axC, "RIM", 1.9, [-1, 0, 1]),
                          (axD, "MID-RANGE", 1.9, [-1, 0, 1]),
                          (axE, "3-PT (implied, reference)", 2.4, [-2, -1, 0, 1, 2])]:
    ax.set_xlim(-xl, xl)
    ax.set_xticks(xt)
    ax.set_xlabel(r"$\zeta$ (points per +1 within-team SD)", fontsize=7.5, labelpad=2)
    ax.set_title(title, loc="right", fontsize=7.6, pad=5, color="#4B5563", fontweight="bold")

# 三栏合成一个面板 C：字母只标一次，放在整组左上
axC.text(-0.72, 1.06, "C", transform=axC.transAxes, fontsize=10, fontweight="bold",
         ha="left", va="bottom")
axD.tick_params(axis="y", labelleft=False)
axE.tick_params(axis="y", labelleft=False)

# 合计 20 个独立估计单元（十类 × 两区）的相关与同号率，与正文 4.3.4 的读数一致
z_r = float(np.corrcoef(z1, z2)[0, 1])
z_sign = float(np.mean(np.sign(z1) == np.sign(z2)))
# 20 个独立单元的 r / 同号率写在图注里（图内不再堆灰字）

# ---------------------------------------------------------------- 共用图例
handles = [
    Line2D([], [], marker="^", ls="none", ms=6.0, mfc="none", mec=GREY, mew=1.0,
           label="First half"),
    Line2D([], [], marker="o", ls="none", ms=4.8, mfc=FG, mec="white", mew=0.7,
           label="Second half (CI crosses 0)"),
    Line2D([], [], marker="o", ls="none", ms=4.8, mfc=C_RED, mec="white", mew=0.7,
           label="Second half CrI > 0"),
    Line2D([], [], marker="o", ls="none", ms=4.8, mfc=C_BLUE, mec="white", mew=0.7,
           label="Second half CrI < 0"),
    Line2D([], [], marker="|", ls="none", ms=7, mew=1.6, color="#1F2933", label="Full sample"),
    Line2D([], [], marker="o", ls="none", ms=7.6, mfc="none", mec="#6B7280", mew=0.9,
           label="Significant in both halves"),
    Line2D([], [], color=LINK, lw=1.0, ls=(0, (4, 3)), label="Sign reversal"),
]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=4,
           frameon=False, fontsize=6.3, handletextpad=0.35, columnspacing=1.5,
           labelspacing=0.5, borderaxespad=0.0)

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig_rq3_combo.{ext}"))
plt.close(fig)
print("[fig] fig_rq3_combo.png / .pdf")
