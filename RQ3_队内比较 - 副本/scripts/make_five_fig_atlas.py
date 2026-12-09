# -*- coding: utf-8 -*-
"""RQ3 五图图册（SVG）：每张图怎么读 + 主要结论。"""
import os

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

OUT = r"C:\Users\gyz20\Desktop\CBA\RQ3_队内比较"
INK, MUTE, BODY = "#1F2933", "#6B7280", "#3A3F4A"
C_POS, C_NEG = "#C12E34", "#005EAA"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Arial"],
    "axes.unicode_minus": True,
    "svg.fonttype": "path",
})

W, H = 13.0, 26.0
fig = plt.figure(figsize=(W, H))

fig.text(0.028, 0.982, "RQ3", fontsize=26, fontweight="bold", color=C_NEG, va="center")
fig.text(0.108, 0.982, "队内战术配置与分差：五张图怎么读", fontsize=21,
         fontweight="bold", color=INK, va="center")
fig.text(0.028, 0.964,
         "2025-26 常规赛 401 场（802 条球队-场次）｜贝叶斯分层模型：控制双方实力、主客场与赛季平均战术习惯，"
         "只用同一支球队的场间波动识别",
         fontsize=9.4, color=MUTE, va="center")
fig.text(0.028, 0.950,
         "效应单位：分差变化（分）／队内 1 个标准差（SD）；占比之和恒为 100%，故每条系数都是「相对其他战术」的此消彼长。",
         fontsize=9.4, color=MUTE, va="center")

ROWS = [
    ("fig1_tactic_main.png", "图 1　主结果：九类战术的效应（a）与「战术 × 位置」（b）",
     "  (a) 森林图：每行一个战术，点 = 后验均值 δ*，横线 = 95% 可信区间（CrI）；红/蓝只用于「区间不含 0」的项。\n"
     "  读法：同一支球队比自己的赛季平均多打 1 个 SD 的该战术，分差平均变化多少分。\n"
     "  (b) 热图：10 个战术 × 3 个终结区域；每行三格之和为 0（相对该战术自己的三区平均），\n"
     "  所以看的是「同样的战术量，球落在哪个区域更有效」，不是绝对水平。加粗 = CrI 不含 0。",
     "空切 +1.77、挡拆持球人 −1.09 是区间不含 0 的两端；面框单打 +0.64、无球掩护 −0.88 同为显著。\n"
     "区域层：转换进攻 篮下 +1.07 / 中距 −1.05；顺下 篮下 +0.48 / 三分 −0.48；手递手三分 +0.43；低位中距 −0.52。"),

    ("fig2_delta_stability.png", "图 2　δ* 的时间稳定性：全样本 vs 前半季 vs 后半季",
     "  菱形 = 全样本估计，空心三角 = 前半季，实心圆 = 后半季（红/蓝仍表示后半季 CrI 不含 0）。\n"
     "  虚线 = 两半符号相反；实线 = 同号。圆点外的细环 = 两半都显著。\n"
     "  读法：三个标记靠得越近，这个结论越不依赖「恰好选了哪半段数据」。",
     "只有空切与挡拆持球人在两半都显著、量级接近；面框单打前半季 +1.30、后半季 −0.08。\n"
     "九个 δ* 只有 3 个同号，两半相关 r = 0.55。"),

    ("fig3_zeta_stability.png", "图 3　ζ（战术 × 区域）的时间稳定性",
     "  20 个「战术 × 区域」系数：上排篮下、下排中距（三分是参照，故不出现在图里）。\n"
     "  标记含义与图 2 相同；细环 = 两半都显著。\n"
     "  读法：这一层每格样本更薄，稳定性天然比图 2 差——所以更要看「有没有环」而不是看单个点。",
     "20 个 ζ 只有 10 个同号，两半相关 r = 0.27；两半都显著的只剩 1 格（转换进攻 × 中距）。\n"
     "因此图 1b 的六个显著格只能用来看方向，不能变成「某队应把某区域提高几个百分点」的处方。"),

    ("fig4_out_of_sample.png", "图 4　样本外检验：换一批比赛还准不准",
     "  八种切分：一次时间切分（前半季 → 后半季）、五次「留出 5 支球队」、两次逐月外推。\n"
     "  横轴 = 样本外 R²（在没参与拟合的比赛上，模型解释了多少分差方差）；虚线 = 全样本内拟合的 R² 0.61。\n"
     "  读法：点离虚线越近，过拟合越少；但 R² 只衡量平均意义上的解释力，不代表单场能算准。",
     "样本外 R² 落在 0.41-0.56（中位数 0.48），与 0.61 差距不大：模型没有严重过拟合、能迁移到新比赛；\n"
     "但分项系数不稳（图 2、图 3），所以结论只能落在最强的两项上。"),

    ("figS1_pit.png", "图 S1　后验预测检验（补充）：分布形状对不对",
     "  把 802 场的观测分差换算成 PIT（模型认为它该落在哪个分位），再按十分位计数。\n"
     "  灰带 = 完全校准时每个十分位的 95% 期望范围（80.2 ± 16.6），虚线 = 期望值 80.2。\n"
     "  读法：点落在灰带内 = 观测分布与模型生成的数据一致；空心圈 = 落在带外。",
     "10 个十分位里 9 个落在带内，只有第 6 格（100 场）略高于上界 96.8，属单格波动；\n"
     "整体校准良好，不存在「模型系统性高估/低估分差形态」的问题。"),
]

ROW_TOPS = [0.928, 0.788, 0.648, 0.508, 0.368]
ROW_H = 0.118
IMG_W = 0.600

_ALIAS = {"fig1_tactic_main.png": ["fig1_tactic_main.png", "fig-01-figure-1.png",
                                    "fig1_within_tactic_forest.png"]}


def _resolve(name):
    for cand in _ALIAS.get(name, [name]):
        p = os.path.join(OUT, cand)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


for (fname, title, how, finding), y_top in zip(ROWS, ROW_TOPS):
    path = _resolve(fname)
    im = mpimg.imread(path)
    ih, iw = im.shape[0], im.shape[1]
    box_w, box_h = IMG_W * W, ROW_H * H
    scale = min(box_w / iw, box_h / ih)
    w_in, h_in = iw * scale, ih * scale
    ax = fig.add_axes([0.028, y_top - ROW_H + (ROW_H - h_in / H) / 2, w_in / W, h_in / H])
    ax.imshow(im)
    ax.axis("off")

    fig.text(0.028, y_top + 0.014, title, fontsize=12.2, fontweight="bold", color=INK, va="center")
    fig.text(0.625, y_top + 0.002, how, fontsize=9.4, color=BODY, va="top", linespacing=1.55)
    fig.text(0.625, y_top - 0.075, finding, fontsize=9.4, color=INK, va="top", linespacing=1.55)

fig.text(0.028, 0.205, "主要结论", fontsize=13, fontweight="bold", color=INK, va="center")

concl = [
    ("1", C_POS, "稳的只有两条：空切 +1.77、挡拆持球人 −1.09",
     "两者都通过了「前后半季重估」；面框单打 +0.64 主要来自前半季、无球掩护 −0.88 依赖合并样本，各自要加限定。"),
    ("2", "#2B821D", "位置层只讲方向，不讲处方",
     "转换进攻攻筐优于中距（+1.07 vs −1.05）、顺下攻筐优于外弹（+0.48 vs −0.48）、手递手三分 +0.43；"
     "但 20 个系数只有 1 格两半同时显著。"),
    ("3", C_NEG, "模型能解释、不能预测，也不能当因果",
     "样本外 R² 0.41-0.56（全样本 0.61）说明关系可迁移；但战术与比分同场测量，"
     "「挡拆持球人为负」更可能是落后方的反向选择，不能读成「少打挡拆就能赢」。"),
]
for k, (num, col, head, body) in enumerate(concl):
    y = 0.172 - k * 0.056
    fig.text(0.028, y, num, fontsize=12, fontweight="bold", color=col, va="center")
    fig.text(0.046, y, head, fontsize=10.6, fontweight="bold", color=INK, va="center")
    fig.text(0.046, y - 0.019, body, fontsize=9.0, color=BODY, va="center")

fig.text(0.028, 0.010,
         "注：R² 的口径为「1 − 残差方差 / 分差方差」；CrI 是贝叶斯后验可信区间，与频率学派置信区间不是同一概念，"
         "但在「区间是否包含 0」这一判断上可以同样使用。",
         fontsize=8.4, color=MUTE, va="bottom")

svg = os.path.join(OUT, "rq3_five_figures.svg")
png = os.path.join(OUT, "rq3_five_figures.png")
fig.savefig(svg, format="svg", bbox_inches="tight")
fig.savefig(png, dpi=200, bbox_inches="tight")
print("saved", svg)
