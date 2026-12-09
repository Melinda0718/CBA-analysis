#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成「逆伽马先验 IG(0.5,0.5)」讲解图（SVG + PNG）。

输出
----
RQ3_队内比较/figs/ig_prior_explainer.svg
RQ3_队内比较/figs/ig_prior_explainer.png
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import invgamma, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figs")
os.makedirs(OUT, exist_ok=True)

BLUE, RED, ORANGE = "#2563eb", "#dc2626", "#ea580c"
GREEN, PURPLE, GRAY = "#059669", "#7c3aed", "#64748b"
INK, MUTED, GRID = "#0f172a", "#475569", "#e2e8f0"


def pick_font() -> str:
    prefer = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]
    names = {f.name for f in fm.fontManager.ttflist}
    for p in prefer:
        if p in names:
            return p
    return "DejaVu Sans"


plt.rcParams.update({
    "font.sans-serif": [pick_font(), "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "svg.fonttype": "path",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
})


def style(ax, title: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", color=INK, loc="left", pad=9)
    ax.grid(True, ls=":", lw=0.7, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9.5)


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.4), dpi=100)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.885, bottom=0.075,
                        hspace=0.42, wspace=0.20)

    # ---------------- A. IG(0.5,0.5) 的密度 ----------------
    ax = axes[0, 0]
    a = b = 0.5
    x = np.linspace(1e-4, 4.2, 4000)
    y = invgamma.pdf(x, a, scale=b)
    ax.plot(x, y, color=BLUE, lw=2.6, zorder=3)
    ax.fill_between(x, y, color=BLUE, alpha=0.10, zorder=2)

    mode = b / (a + 1)
    med = float(invgamma.ppf(0.5, a, scale=b))
    ax.axvline(mode, color=RED, ls=(0, (4, 3)), lw=1.2, zorder=4)
    ax.plot([med], [invgamma.pdf(med, a, scale=b)], "o", color=RED, ms=5, zorder=5)
    ax.annotate("众数 0.33", xy=(mode, 0.463), xytext=(0.52, 0.455),
                fontsize=10, color=RED,
                arrowprops=dict(arrowstyle="-", color=RED, lw=1.0))
    ax.annotate("中位数 2.20", xy=(med, 0.032), xytext=(1.55, 0.20),
                fontsize=10, color=RED,
                arrowprops=dict(arrowstyle="-", color=RED, lw=1.0))
    ax.annotate("", xy=(4.16, 0.02), xytext=(3.42, 0.02),
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.2))
    ax.text(3.05, 0.042, "→ 1000+", fontsize=9, color=GRAY)

    box = ("众数 0.33　中位数 2.20\n"
           "95% 区间 [0.20, 1018]\n"
           "均值 = ∞（a<1）\n"
           "P(τ²<0.1)=0.16%\n"
           "P(τ²>10)=24.8%")
    ax.text(1.58, 0.315, box, fontsize=9.3, color=INK, linespacing=1.55,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#cbd5e1", lw=0.8))

    ax.set_xlim(0, 4.2)
    ax.set_ylim(0, 0.51)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("τ²（20 个位置系数的共同方差）", fontsize=10.5)
    ax.set_ylabel("概率密度", fontsize=10.5)
    style(ax, "A. 峰在 0.33，但 25% 的质量在 10 以上")

    # ---------------- B. 形状参数 a 的作用 ----------------
    ax = axes[0, 1]
    xs = np.logspace(-2, 2, 1200)
    for aa, c, lab, lw in [(0.5, BLUE, "a = 0.5（本模型）", 2.4),
                           (1, GREEN, "a = 1", 1.5),
                           (2, ORANGE, "a = 2", 1.5),
                           (5, PURPLE, "a = 5", 1.5)]:
        ax.semilogx(xs, invgamma.pdf(xs, aa, scale=aa), color=c, lw=lw, label=lab)
    ax.set_xlim(0.01, 100)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    ax.text(0.012, 1.03, "固定边际尺度 √(b/a)=1，只改形状 a",
            fontsize=9.2, color=MUTED)
    ax.annotate("a<1：重尾，均值不存在", xy=(25, 0.006),
                xytext=(3.8, 0.17), fontsize=9.2, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0,
                                connectionstyle="arc3,rad=-0.15"))
    ax.set_xlabel("τ²（对数轴）", fontsize=10.5)
    ax.set_ylabel("概率密度", fontsize=10.5)
    style(ax, "B. a 越小尾巴越重；a 越大越集中")

    # ---------------- C. 共轭更新 ----------------
    ax = axes[1, 0]
    xc = np.linspace(0.01, 5.2, 3000)
    prior = invgamma.pdf(xc, 0.5, scale=0.5)
    post = invgamma.pdf(xc, 10.5, scale=3.5)      # n=20, Σζ²=6
    post2 = invgamma.pdf(xc, 10.5, scale=30.5)    # n=20, Σζ²=60
    ax.plot(xc, prior, color=BLUE, lw=2.2, label="先验 IG(0.5, 0.5)")
    ax.plot(xc, post, color=RED, lw=2.6, label="后验 IG(10.5, 3.5)")
    ax.plot(xc, post2, color=ORANGE, lw=1.6, ls=(0, (5, 2)),
            label="后验 IG(10.5, 30.5)（Σζ²=60）")
    ax.fill_between(xc, post, color=RED, alpha=0.08)

    ax.text(0.62, 0.42, "先验：宽而低", fontsize=9.5, color=BLUE)
    ax.text(0.05, 4.15, "后验：窄而尖", fontsize=9.5, color=RED)
    ax.text(1.35, 2.45,
            "τ² | ζ ~ IG(0.5 + 20/2, 0.5 + Σζ²/2)\n"
            "= IG(10.5, 3.5)　（若 Σζ²=6）\n"
            "a: 0.5 → 10.5　　b: 0.5 → 3.5",
            fontsize=9.4, color=INK, linespacing=1.55,
            bbox=dict(boxstyle="round,pad=0.45", fc="#fff7ed", ec="#fdba74", lw=0.8))
    ax.annotate("一个 ζ≈7.5 就把 τ² 拉高\n→ 所有 ζ 的收缩变弱",
                xy=(2.65, 0.462), xytext=(2.85, 0.98),
                fontsize=9.2, color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0))

    ax.set_xlim(0, 5.2)
    ax.set_ylim(0, 4.4)
    ax.set_xlabel("τ²", fontsize=10.5)
    ax.set_ylabel("概率密度", fontsize=10.5)
    style(ax, "C. 一行代数：先验 + 20 个 ζ → 后验")

    # ---------------- D. 边际先验：柯西 vs 正态 ----------------
    ax = axes[1, 1]
    xd = np.linspace(-8, 8, 2000)
    ax.semilogy(xd, 1 / (np.pi * (1 + xd ** 2)), color=PURPLE, lw=2.3,
                label="柯西 = t1（边际先验）")
    ax.semilogy(xd, norm.pdf(xd), color=GREEN, lw=1.8, ls="--",
                label="N(0, 1)（对照）")
    for v in (-5, 5):
        ax.axvline(v, color="#94a3b8", lw=0.9, ls=":")
    ax.text(5.25, 0.022, "P(|ζ|>5)=12.6%", fontsize=9.5, color=PURPLE)
    ax.text(5.15, 2.2e-8, "5.7e-7", fontsize=9.5, color=GREEN)
    ax.set_xlim(-8, 8)
    ax.set_ylim(1e-8, 1.0)
    ax.legend(fontsize=9, frameon=False, loc="lower center")
    ax.set_xlabel("ζ（分）", fontsize=10.5)
    ax.set_ylabel("概率密度（对数轴）", fontsize=10.5)
    style(ax, "D. 积掉 τ²：ζ 的边际是柯西，不是正态")

    fig.suptitle("逆伽马 IG(0.5, 0.5)：长什么样、为什么能一行更新",
                 fontsize=19, fontweight="bold", color=INK, x=0.065, ha="left", y=0.965)
    fig.text(0.065, 0.928,
             "RQ3 位置块：ζ_k | τ² ~ N(0, τ²)，τ² ~ IG(0.5, 0.5)；"
             "示例取 n=20、Σζ²=6（按 20 个 ζ 的后验均值粗算）",
             fontsize=10.8, color=MUTED)
    fig.text(0.065, 0.022,
             "IG(a,b) 密度：f(x) = b^a / Γ(a) · x^(−a−1) · e^(−b/x)，x>0　｜　"
             "若 1/τ² ~ Gamma(a,b)，则 τ² ~ IG(a,b)　｜　"
             "共轭更新：a → a+n/2，b → b+Σζ²/2",
             fontsize=9.2, color=MUTED)

    svg = os.path.join(OUT, "ig_prior_explainer.svg")
    png = os.path.join(OUT, "ig_prior_explainer.png")
    fig.savefig(svg, format="svg")
    fig.savefig(png, format="png", dpi=200)
    print("saved:", svg)
    print("saved:", png)


if __name__ == "__main__":
    main()
