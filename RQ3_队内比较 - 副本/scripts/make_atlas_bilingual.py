# -*- coding: utf-8 -*-
"""RQ3 图册（中/英双语）：表 1–2 + 五图 + 读法 + 主要结论。用法：ATLAS_LANG=zh|en。"""
import os

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = r"C:\Users\gyz20\Desktop\CBA\RQ3_队内比较"
LANG = os.environ.get("ATLAS_LANG", "en")

INK, MUTE, BODY = "#1F2933", "#6B7280", "#3A3F4A"
C_POS, C_NEG = "#C12E34", "#005EAA"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": (["Microsoft YaHei", "Arial"] if LANG == "zh" else ["Arial"]),
    "axes.unicode_minus": True,
    "svg.fonttype": "path",
})

coef = pd.read_csv(os.path.join(OUT, "20_bayes_coefficients.csv"), encoding="utf-8-sig")
coef = coef[coef["战术"] != "Putbacks"].copy()
coef["sig"] = (coef["对比_2.5%"] > 0) | (coef["对比_97.5%"] < 0)
coef = coef.sort_values("对比_每SD", ascending=False)

TAC_ORDER = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
             "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
_mat = pd.read_csv(os.path.join(OUT, "00_team_game_matrix.csv"), encoding="utf-8-sig")
_own = [f"own_s{i+1}" for i in range(10)]
_opp = [f"opp_s{i+1}" for i in range(10)]
_diff = pd.DataFrame({tac: _mat[o] for tac, o in zip(TAC_ORDER, _own)})
_resid = _diff - _diff.groupby(_mat["team"]).transform("mean")
SD_PP = {tac: float(_resid[tac].std(ddof=0)) for tac in TAC_ORDER}

zone = pd.read_csv(os.path.join(OUT, "27b_bayes_zone_centered.csv"), encoding="utf-8-sig")
zone = zone[zone["显著"]].copy().sort_values("相对平均", ascending=False)

TN_ZH = {"Cut": "空切", "Isolation": "面框单打", "Pick & Roll Roll Man": "挡拆顺下",
         "Spot up": "定点接球", "Transitions": "转换进攻", "Handoff": "手递手",
         "Post up": "低位背打", "Off screen": "无球掩护",
         "Pick & Roll Ball Handler": "挡拆持球人"}
TN_EN = {"Cut": "Cut", "Isolation": "Isolation", "Pick & Roll Roll Man": "PnR Roll Man",
         "Spot up": "Spot Up", "Transitions": "Transitions", "Handoff": "Handoff",
         "Post up": "Post Up", "Off screen": "Off Screen",
         "Pick & Roll Ball Handler": "PnR Ball Handler"}
ZN = {"basket": ("篮下", "Rim"), "mid": ("中距", "Mid-range"), "three": ("三分", "3-PT")}

TXT = {
 "zh": dict(
  title="队内战术配置与分差：主结果、稳定性与样本外检验",
  sub1="2025–26 常规赛 401 场（802 条球队—场次）｜贝叶斯分层模型：控制双方实力、主客场与赛季平均战术习惯，"
       "只用同一支球队的场间波动识别",
  sub2="效应单位：分差变化（分）／队内 1 个标准差（SD）；占比之和恒为 100%，故每条系数都是「相对其他战术」的此消彼长。",
  t1="表 1　九类战术的队内效应（δ*，完整模型）",
  h1=["战术", "δ*（分/SD）", "95% CrI", "分/pp", "1 SD（pp）", "P(方向)"],
  t2="表 2　「战术×位置」中 CrI 不含 0 的 6 格",
  h2=["战术", "区域", "相对三区平均", "95% CrI"],
  tnote="表 1 读法：δ* 是「该战术占比相对其余九类平均」的对比，已除以队内 SD，可直接横向比大小；"
        "加粗 = 95% CrI 不含 0。  表 2 读法：每行三格之和为 0，只看相对偏离，不能读绝对水平。",
  figs=[
   ("fig1_tactic_main.png", "图 1　主结果：（a）九类战术效应、（b）战术 × 终结位置",
    "  (a) 点 = 后验均值，横线 = 95% CrI；红/蓝仅用于「区间不含 0」的项。读法：同一支球队比自己的赛季平均\n"
    "  多打 1 个 SD 的该战术，分差平均变化多少分。\n"
    "  (b) 每行三格之和为 0，看的是「同样的战术量，球落在哪个区域更有效」，加粗 = CrI 不含 0。",
    "空切 +1.77、挡拆持球人 −1.09；区域层：转换 篮下 +1.07 / 中距 −1.05，顺下 篮下 +0.48 / 三分 −0.48。"),
   ("fig2_delta_stability.png", "图 2　δ* 的时间稳定性：全样本 vs 前半季 vs 后半季",
    "  菱形 = 全样本，空心三角 = 前半季，实心圆 = 后半季；虚线 = 两半符号相反，圆点外细环 = 两半都显著。\n"
    "  读法：三个标记越近，结论越不依赖「恰好选了哪半段数据」。",
    "只有空切与挡拆持球人两半都显著；九个 δ* 仅 3 个同号，两半相关 r = 0.55。"),
   ("fig3_zeta_stability.png", "图 3　ζ（战术 × 区域）的时间稳定性",
    "  20 个系数：上排篮下、下排中距（三分作参照）。标记含义同图 2；细环 = 两半都显著。\n"
    "  读法：每格样本更薄，稳定性天然更差——看「有没有环」，不要盯单个点。",
    "20 个 ζ 仅 10 个同号（r = 0.27），两半都显著只剩 1 格（转换进攻 × 中距）。"),
   ("fig4_out_of_sample.png", "图 4　样本外检验：换一批比赛还准不准",
    "  八种切分（时间、留出 5 队、逐月）的样本外 R²；虚线 = 全样本内拟合的 0.61。\n"
    "  读法：点离虚线越近，过拟合越少；R² 只衡量平均解释力，不代表单场算得准。",
    "样本外 R² 0.41–0.56（中位数 0.48），没有严重过拟合，但分项系数不稳。"),
   ("figS1_pit.png", "图 S1　后验预测检验（补充）：分布形状对不对",
    "  观测分差换算成 PIT 后按十分位计数；灰带 = 完全校准时的 95% 期望范围（80.2 ± 16.6）。\n"
    "  读法：点落在灰带内 = 观测分布与模型生成的数据一致。",
    "10 个十分位 9 个落在带内；第 6 格 100 略高于上界 96.8，属单格波动。"),
  ],
  concl_title="主要结论",
  concl=[
   ("1", C_POS, "核心发现：只有两项战术展现出跨半程的稳健收益",
    ["空切（Cut）：当球队空切频率比平时多出 1 个标准差时，预期能多赢 1.77 分。",
     "挡拆持球人（PnR Ball Handler）：当球队比平时更多打持球挡拆时，预期分差减少 1.09 分。",
     "补充说明：面框单打（+0.64）的收益主要集中在上半赛季；无球掩护（−0.88）则依赖全样本数据。"
     "这两项的稳定性较差、受时段影响较大，解读时需谨慎。"]),
   ("2", "#2B821D", "位置层规律：终结区域的「空间价值」方向明确",
    ["转换进攻：直接攻击篮筐的效果远优于中距离急停（+1.07 vs −1.05）。",
     "挡拆配合：顺下攻筐优于外弹（+0.48 vs −0.48）。",
     "无球跑动：手递手后的三分出手同样具备正向收益（+0.43）。",
     "注：受限于微观样本切分，部分系数的统计显著性偏弱，但战术方向高度一致——"
     "无论在何种战术下，「离篮筐更近」或「更具空间价值」的终结方式始终是提升进攻效率的关键。"]),
   ("3", C_NEG, "因果提示：模型解释现象，但不能直接开具「战术处方」",
    ["本模型致力于解释比赛现象，而非预测赛果或指导因果（样本外解释力 R² 为 0.41–0.56，"
     "说明战术与比赛走势的关联具备跨样本参考价值）。",
     "需要警惕「反向因果」：战术使用与比分是实时同步发生的。例如「挡拆持球人」呈现负效应，"
     "极大概率是落后方在追分阶段被迫大量使用该战术，而不是「打挡拆导致输球」。",
     "因此不能简单解读为「少打挡拆就能赢」，必须结合比赛的临场情境与比分节点来考量。"]),
  ],
  foot="注：R² = 1 − 残差方差 / 分差方差；CrI 为贝叶斯后验可信区间，与频率学派置信区间不是同一概念，"
       "但在「区间是否包含 0」这一判断上可以同样使用。",
 ),
 "en": dict(
  title="Within-team tactical configuration and margin: main results, stability, out-of-sample",
  sub1="2025-26 CBA regular season, 401 games (802 team-game rows) | Bayesian hierarchical model controlling for "
       "both teams' strength, home court and season-average tactical habits; identification comes from within-team "
       "game-to-game variation",
  sub2="Effects are changes in margin (points) per +1 within-team SD. Because shares sum to 100%, every coefficient "
       "is relative to the other tactics.",
  t1="Table 1. Within-team effects of the nine tactics (δ*, full model)",
  h1=["Tactic", "δ* (pts/SD)", "95% CrI", "pts/pp", "1 SD (pp)", "P(dir.)"],
  t2="Table 2. Tactic × location cells whose 95% CrI excludes 0 (6 of 30)",
  h2=["Tactic", "Zone", "vs own 3-zone mean", "95% CrI"],
  tnote="Table 1: δ* contrasts a tactic's share against the mean of the other nine, rescaled by the within-team SD, "
        "so columns are directly comparable; bold = 95% CrI excludes 0.   Table 2: the three cells of each row sum "
        "to 0, so read relative deviations only.",
  figs=[
   ("fig1_tactic_main.png", "Figure 1. Main results: (a) nine tactics, (b) tactic × location",
    "  (a) Dot = posterior mean, bar = 95% CrI; red/blue only when the CrI excludes 0. Reading: how much the margin\n"
    "  changes when a team uses this tactic 1 SD more than its own season average.\n"
    "  (b) Each row sums to 0: which zone is better for the same amount of the tactic. Bold = CrI excludes 0.",
    "Cut +1.77 and PnR Ball Handler −1.09; zone level: transition rim +1.07 / mid-range −1.05, "
    "roll rim +0.48 / three −0.48."),
   ("fig2_delta_stability.png", "Figure 2. Temporal stability of δ*: full sample vs first vs second half",
    "  Diamond = full sample, open triangle = first half, filled circle = second half; dashed connector = sign flip,\n"
    "  thin ring = significant in both halves. Reading: the closer the three markers, the less the conclusion\n"
    "  depends on which half was used.",
    "Only Cut and PnR Ball Handler are significant in both halves; 3 of 9 δ* keep their sign, r = 0.55."),
   ("fig3_zeta_stability.png", "Figure 3. Temporal stability of ζ (tactic × zone)",
    "  20 coefficients: top block rim, bottom block mid-range (3-PT is the reference). Markers as in Figure 2;\n"
    "  ring = significant in both halves. Reading: cells carry less data, so stability is weaker by construction -\n"
    "  look for rings, not single points.",
    "10 of 20 ζ keep their sign (r = 0.27); only one cell is significant in both halves (transitions × mid-range)."),
   ("fig4_out_of_sample.png", "Figure 4. Out-of-sample checks: does it still work on new games?",
    "  Eight splits (temporal, leave-5-teams-out, rolling months); dashed line = in-sample R² of 0.61.\n"
    "  Reading: closer to the line means less overfitting; R² measures average explanatory power only, not\n"
    "  single-game accuracy.",
    "Out-of-sample R² 0.41-0.56 (median 0.48): no severe overfitting, but item-level coefficients are unstable."),
   ("figS1_pit.png", "Figure S1. Posterior predictive check (supplementary): is the shape right?",
    "  Observed margins mapped to the PIT and counted by decile; grey band = 95% expected range under perfect\n"
    "  calibration (80.2 ± 16.6). Reading: points inside the band mean the observed data look like model-generated\n"
    "  data.",
    "9 of 10 deciles fall inside the band; only the 6th (100 games) is slightly above 96.8."),
  ],
  concl_title="Conclusions",
  concl=[
   ("1", C_POS, "Core finding: only two tactics are robust across halves",
    ["Cut: using 1 SD more cutting than usual is associated with a margin 1.77 points higher.",
     "PnR Ball Handler: using more on-ball pick-and-roll than usual is associated with a margin 1.09 points lower.",
     "Caveat: the +0.64 for isolation comes mainly from the first half, and the −0.88 for off-ball screens depends "
     "on the pooled sample; both are period-sensitive and should be read with caution."]),
   ("2", "#2B821D", "Location layer: the spatial value of finishing spots is directionally clear",
    ["Transitions: attacking the rim clearly beats mid-range pull-ups (+1.07 vs −1.05).",
     "Pick-and-roll: rolling to the rim beats popping (+0.48 vs −0.48).",
     "Off-ball movement: three-pointers off hand-offs are also positive (+0.43).",
     "Note: with fine-grained splits some coefficients are only weakly significant, yet the direction is "
     "consistent - finishing closer to the rim, or with more spatial value, is consistently better."]),
   ("3", C_NEG, "Causal caveat: the model explains games, it does not prescribe tactics",
    ["The model aims to explain games rather than predict outcomes or license causal advice (out-of-sample "
     "R² 0.41-0.56 suggests the association transfers across samples).",
     "Beware reverse causality: tactics and score evolve together. The negative sign for on-ball pick-and-roll "
     "most likely reflects trailing teams using it heavily to chase points, not that running it loses games.",
     "It should not be read as 'run fewer pick-and-rolls and you will win'; the score situation and game context "
     "must be considered."]),
  ],
  foot="Note: R² = 1 − residual variance / margin variance. CrI is a Bayesian credible interval, not a frequentist "
       "confidence interval, although the 'excludes 0' rule works the same way.",
 ),
}
T = TXT[LANG]
TN = TN_ZH if LANG == "zh" else TN_EN
SEP = " 至 " if LANG == "zh" else " to "

W, H = 13.0, 30.0
fig = plt.figure(figsize=(W, H))


def Y(inch):
    return 1.0 - inch / H


def num(v, nd=2):
    return f"{v:+.{nd}f}".replace("-", "\u2212")


def draw_table(x0, y0, w, h, title, header, rows, widths, fs=7.6, hl=()):
    ax = fig.add_axes([x0, y0, w, h])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.text(x0, y0 + h + 0.006, title, fontsize=9.8, fontweight="bold", color=INK, va="bottom")
    xs = np.cumsum([0] + list(widths)) / sum(widths)
    nrow = len(rows) + 1
    rh = 1.0 / (nrow + 1.15)
    for j, htxt in enumerate(header):
        ax.text((xs[j] + xs[j + 1]) / 2, 1 - rh * 0.75, htxt, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=INK)
    ax.plot([0, 1], [1 - rh * 1.15, 1 - rh * 1.15], color=INK, lw=0.9)
    for i, row in enumerate(rows):
        yv = 1 - rh * (1.9 + i)
        for j, cell in enumerate(row):
            ax.text((xs[j] + xs[j + 1]) / 2, yv, cell, ha="center", va="center",
                    fontsize=fs, color=INK, fontweight="bold" if i in hl else "normal")
    ax.plot([0, 1], [1 - rh * (1.9 + len(rows) - 0.35), 1 - rh * (1.9 + len(rows) - 0.35)],
            color=INK, lw=0.9)


fig.text(0.028, Y(0.55), "RQ3", fontsize=27, fontweight="bold", color=C_NEG, va="center")
fig.text(0.108, Y(0.55), T["title"], fontsize=19.5 if LANG == "zh" else 18.5,
         fontweight="bold", color=INK, va="center")
fig.text(0.028, Y(1.02), T["sub1"], fontsize=9.4, color=MUTE, va="center")
fig.text(0.028, Y(1.28), T["sub2"], fontsize=9.4, color=MUTE, va="center")


def pdir(r):
    p = float(r["P(对比>0)"])
    pm = max(p, 1 - p)
    sign = ">" if p >= 0.5 else "<"
    return f"{pm:.3f}（{sign}0）" if LANG == "zh" else f"{pm:.3f} ({sign}0)"


t1_rows = [[TN[r["战术"]], num(r["对比_每SD"]),
            f"{num(r['对比_2.5%'])}{SEP}{num(r['对比_97.5%'])}",
            num(r["对比_每pp"], 3), f"{SD_PP[r['战术']]:.1f}", pdir(r)]
           for _, r in coef.iterrows()]
hl1 = tuple(i for i, r in enumerate(coef.itertuples()) if r.sig)
draw_table(0.028, Y(5.55), 0.470, Y(1.95) - Y(5.55), T["t1"], T["h1"], t1_rows,
           [1.35, 1.05, 2.05, 0.85, 0.7, 1.2], hl=hl1)

t2_rows = [[TN[r["战术"]], ZN[r["区域"]][0 if LANG == "zh" else 1], num(r["相对平均"]),
            f"{num(r['2.5%'])}{SEP}{num(r['97.5%'])}"] for _, r in zone.iterrows()]
draw_table(0.525, Y(5.55), 0.440, Y(1.95) - Y(5.55), T["t2"], T["h2"], t2_rows,
           [1.30, 0.75, 1.15, 1.90])

fig.text(0.028, Y(5.78), T["tnote"], fontsize=8.2, color=MUTE, va="center")

ALIAS = {"fig1_tactic_main.png": ["fig1_tactic_main.png", "fig-01-figure-1.png"]}
IMG_W, ROW_H_IN = 0.600, 3.05
tops_in = [6.36, 9.98, 13.60, 17.22, 20.84]

for (fname, title, how, finding), top_in in zip(T["figs"], tops_in):
    path = next((os.path.join(OUT, c) for c in ALIAS.get(fname, [fname])
                 if os.path.exists(os.path.join(OUT, c))), None)
    im = mpimg.imread(path)
    ih, iw = im.shape[0], im.shape[1]
    scale = min(IMG_W * W / iw, ROW_H_IN / ih)
    w_in, h_in = iw * scale, ih * scale
    ax = fig.add_axes([0.028, Y(top_in + h_in), w_in / W, h_in / H])
    ax.imshow(im, interpolation="lanczos")
    ax.axis("off")
    fig.text(0.028, Y(top_in - 0.22), title, fontsize=11.4 if LANG == "zh" else 10.8,
             fontweight="bold", color=INK, va="center")
    fig.text(0.625, Y(top_in + 0.02), how, fontsize=8.9 if LANG == "zh" else 8.5,
             color=BODY, va="top", linespacing=1.55)
    fig.text(0.625, Y(top_in + 1.55), finding, fontsize=8.9 if LANG == "zh" else 8.5,
             color=INK, va="top", linespacing=1.55)

cax = fig.add_axes([0.028, Y(29.75), 0.944, Y(24.35) - Y(29.75)])
cax.set_xlim(0, 1)
cax.set_ylim(0, 1)
cax.axis("off")
cax.text(0.0, 0.985, T["concl_title"], fontsize=13.5, fontweight="bold", color=INK, va="top")

y = 0.915
for numc, col, head, lines in T["concl"]:
    cax.text(0.0, y, numc, fontsize=11.5, fontweight="bold", color=col, va="top")
    cax.text(0.022, y, head, fontsize=10.6 if LANG == "zh" else 10.0,
             fontweight="bold", color=INK, va="top")
    y -= 0.072
    for ln in lines:
        cax.text(0.022, y, ln, fontsize=8.9 if LANG == "zh" else 8.4, color=BODY, va="top")
        y -= 0.055
    y -= 0.020

cax.text(0.0, 0.012, T["foot"], fontsize=8.2, color=MUTE, va="bottom")

svg = os.path.join(OUT, f"rq3_atlas_{LANG}.svg")
png = os.path.join(OUT, f"rq3_atlas_{LANG}.png")
fig.savefig(svg, format="svg", dpi=600, bbox_inches="tight")
fig.savefig(png, dpi=120, bbox_inches="tight")
print("saved", svg)
