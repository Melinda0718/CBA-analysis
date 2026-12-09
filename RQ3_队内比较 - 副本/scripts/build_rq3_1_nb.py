# -*- coding: utf-8 -*-
"""生成并执行 RQ3.1 的 notebook：按球队风格分层（描述 + δ* + ζ，森林图）。

风格来自 应用示例_战术面板/panel_data.json（人工三分：挡拆驱动 / 转换单打 / 无球联动）。
设计与主模型同口径：队内离差 W(9 项，Putbacks 参照) + 队间均值 D_b(9) + 战术内 mix Wmix(20，三分参照)。
估计用 OLS + 球队固定效应 + 按球队聚类稳健 SE（与方法学附录的探索性分层一致），
所以得到的是"未收缩"的分层估计，与主模型的贝叶斯收缩值不可直接并列——这一点写进 notebook 与正文。

输出：RQ3_队内比较/RQ3.1_按球队风格分层.ipynb
      RQ3_队内比较/rq31_delta_by_style.csv、rq31_zeta_by_style.csv
      RQ3_队内比较/fig_rq31_delta.png/.pdf、fig_rq31_zeta.png/.pdf
"""
import json
import os

import nbformat as nbf
from nbclient import NotebookClient

BASE = r"C:\Users\gyz20\Desktop\CBA"
NB_PATH = os.path.join(BASE, "RQ3_队内比较", "RQ3.1_按球队风格分层.ipynb")

CELLS = []


def md(src):
    CELLS.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    CELLS.append(nbf.v4.new_code_cell(src.strip("\n")))


md(r"""
# RQ3.1　按球队风格分层：描述、战术效应、战术×位置效应

**要回答什么**：主模型把 20 支队放在一起估一条 δ\*；但球队打法分成三族（挡拆驱动 7 / 转换单打 6 /
无球联动 7，按主导战术人工区分，口径见应用示例）。这层检查的问题是：**同一套队内对比，在不同风格里
方向与量级是否一致**。

**三条产出**：

1. 描述——每组的队数、场次、胜率、场均净胜、十类战术占比均值；
2. 战术效应 δ\*——每组单独重估，1/9 对比，森林图（三组并排）；
3. 战术×位置效应 ζ——每组的 20 个自由格（十类 × 篮下/中距），三分格由 −(篮下+中距) 推得并给出正确 SE，
   森林图（三区并排）。

**口径与限制**：模型设定与主模型同一套设计矩阵（队内离差 W 9 项、队间均值 D_b 9 项、战术内 mix 20 项），
但这里用 **OLS + 球队固定效应 + 按球队聚类稳健 SE**，是*未收缩*估计，与主模型的贝叶斯分层收缩值
**不可直接并列**（分层后每组只有 6–7 队，收缩值会更稳）；本 notebook 只用来看**方向与跨风格一致性**。
""")

code(r"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5,
    "figure.dpi": 120, "savefig.dpi": 600, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    "axes.spines.top": False, "axes.spines.right": False,
})

BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
RQ3 = os.path.join(BASE, "RQ3_队内比较")

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
EN = {"Transitions": "Transitions", "Pick & Roll Ball Handler": "PnR Ball Handler",
      "Isolation": "Isolation", "Post up": "Post Up", "Spot up": "Spot Up",
      "Off screen": "Off Screen", "Handoff": "Handoff", "Cut": "Cut",
      "Pick & Roll Roll Man": "PnR Roll Man", "Putbacks": "Putbacks*"}
STYLES = ["挡拆驱动", "转换单打", "无球联动"]
COL = {"挡拆驱动": "#C12E34", "转换单打": "#005EAA", "无球联动": "#2B821D"}
STYLE_EN = {"挡拆驱动": "PnR-driven", "转换单打": "Transition/Iso", "无球联动": "Off-ball"}

panel = json.load(open(os.path.join(BASE, "应用示例_战术面板", "panel_data.json"), encoding="utf-8"))
style_of = {t: s["name"] for s in panel["styles"] for t in s["teams"]}
df = pd.read_csv(os.path.join(RQ3, "00_team_game_matrix.csv"), encoding="utf-8-sig")
df["style"] = df["team"].map(style_of)
assert df["style"].notna().all(), df.loc[df["style"].isna(), "team"].unique()
print("球队-场次", len(df), "| 队", df["team"].nunique())
print(df.groupby("style")["game_id"].nunique())
""")

md(r"""
## 1　描述：三组的基本盘

场次按球队—场次计（每场两条）。占比用**原始百分数**读（RQ3 建模口径是剔除 Other 后闭合，见主稿 4.3.1）。
""")

code(r"""
own = [f"own_s{i+1}" for i in range(10)]
desc = []
for s in STYLES:
    sub = df[df["style"] == s]
    row = {"风格": s, "队数": sub["team"].nunique(), "球队—场次": len(sub),
           "胜率": sub["win"].mean(), "场均净胜": sub["margin"].mean(),
           "场均得分": float("nan")}
    for t, c in zip(TAC, own):
        row[EN[t]] = sub[c].mean()
    desc.append(row)
desc = pd.DataFrame(desc)
share_cols = [EN[t] for t in TAC]
print(desc[["风格", "队数", "球队—场次", "胜率", "场均净胜"]].round(3).to_string(index=False))
print()
print("十类占比均值（%）")
print(desc[["风格"] + share_cols].round(1).to_string(index=False))
""")

md(r"""
## 2　设计矩阵：与主模型同口径

- **A 块（战术占比）**：`w = (own_s − 队均值) / 队内 SD`，9 项（Putbacks 作参照）；另加队间均值 `d̄` 9 项（Mundlak）。
- **B 块（战术内位置）**：每组战术的三区占比 `own_i / own_s`，取 own−opp、去掉三分（参照），
  按队中心化后除以队内 SD，得 20 项。
- 控制：截距、主客、赛前实力 `S`、球队固定效应。

δ\* 由 A 块的 δ 做 1/9 对比得到；ζ 直接取 B 块的 20 个系数，三分格 = −(篮下+中距)。
""")

code(r"""
OWN = [f"own_s{i+1}" for i in range(10)]
OPP = [f"opp_s{i+1}" for i in range(10)]

# --- A：队内离差 + 队间均值 ---
d_s = df[OWN].to_numpy(float)
d_o = df[OPP].to_numpy(float)
Da = d_s - d_o                                    # own - opp
team_meanA = pd.DataFrame(Da).groupby(df["team"].values).transform("mean").to_numpy(float)
sdA = np.sqrt(np.mean((Da - team_meanA) ** 2, axis=0)); sdA[sdA <= 0] = 1
W = ((Da - team_meanA) / sdA)[:, [j for j in range(10) if TAC[j] != "Putbacks"]]
D_b = team_meanA[:, [j for j in range(10) if TAC[j] != "Putbacks"]]

# --- B：战术内三区 mix ---
own_mix = np.column_stack([df[f"own_i{i*3+z+1}"] / df[OWN[i]].clip(lower=1e-6)
                           for i in range(10) for z in range(3)])
opp_mix = np.column_stack([df[f"opp_i{i*3+z+1}"] / df[OPP[i]].clip(lower=1e-6)
                           for i in range(10) for z in range(3)])
Dm = (own_mix - opp_mix)[:, [j for j in range(30) if j % 3 != 2]]
meanB = pd.DataFrame(Dm).groupby(df["team"].values).transform("mean").to_numpy(float)
sdB = np.sqrt(np.mean((Dm - meanB) ** 2, axis=0)); sdB[sdB <= 0] = 1
Wmix = (Dm - meanB) / sdB

S = ((df["S_own"] - df["S_own"].mean()) / df["S_own"].std(ddof=0)).to_numpy(float)
home = df["home"].to_numpy(float)
y = df["margin"].to_numpy(float)
print("W", W.shape, "| D_b", D_b.shape, "| Wmix", Wmix.shape)
""")

md(r"""
## 3　分层估计：OLS + 球队固定效应 + 聚类稳健 SE

每组单独拟合：

```
margin ~ 1 + home + S + W(9) + D_b(9) + Wmix(20) + 队固定效应
```

标准误按球队聚类（每组 6–7 个聚类，属于下限级的聚类数，区间偏窄——这是本层只读方向的原因之一）。
三分格的 SE 用系数协方差算，不用端点相加。
""")

code(r"""
def fit_style(s):
    sub = (df["style"] == s).to_numpy()
    X = np.column_stack([np.ones(sub.sum()), home[sub], S[sub], W[sub], D_b[sub], Wmix[sub]])
    teams = sorted(df.loc[sub, "team"].unique())
    for t in teams[1:]:
        X = np.column_stack([X, (df.loc[sub, "team"] == t).to_numpy(float)])
    yy = y[sub]
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    resid = yy - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for t in teams:
        m = (df.loc[sub, "team"] == t).to_numpy()
        sg = X[m].T @ resid[m]
        meat += np.outer(sg, sg)
    XtX_inv = np.linalg.pinv(X.T @ X)
    n, k = X.shape
    G = len(teams)
    scale = G / (G - 1) * (n - 1) / (n - k)
    cov = scale * XtX_inv @ meat @ XtX_inv
    return beta, cov, len(teams), n


# 系数位置：0 截距 | 1 home | 2 S | 3..11 W(9) | 12..20 D_b(9) | 21..40 Wmix(20)
DEL = []   # 1/9 对比
ZET = []   # ζ（20 个自由格）
meta = []
for s in STYLES:
    beta, cov, G, n = fit_style(s)
    bA = beta[3:12]
    covA = cov[3:12, 3:12]
    delta = np.r_[bA, 0.0]                      # Putbacks 参照
    for j in range(10):
        a = np.zeros(9)
        for kk in range(9):
            a[kk] = (1.0 if TAC[kk] == TAC[j] else 0.0) - (0.0 if TAC[kk] == TAC[j] else 1.0 / 9.0)
        if TAC[j] != "Putbacks":
            pass
        c = a @ delta[:9]
        se = np.sqrt(max(a @ covA @ a, 0.0))
        DEL.append((s, EN[TAC[j]], c, c - 1.96 * se, c + 1.96 * se, se))
    for i in range(10):
        for z, zname in [(0, "RIM"), (1, "MID-RANGE")]:
            k = i * 2 + z
            b = beta[21 + k]; se = np.sqrt(max(cov[21 + k, 21 + k], 0.0))
            ZET.append((s, EN[TAC[i]], zname, b, b - 1.96 * se, b + 1.96 * se))
        # 三分：−(篮下+中距)，协方差给 SE
        k0, k1 = i * 2, i * 2 + 1
        v = -(beta[21 + k0] + beta[21 + k1])
        var = cov[21 + k0, 21 + k0] + cov[21 + k1, 21 + k1] + 2 * cov[21 + k0, 21 + k1]
        se = np.sqrt(max(var, 0.0))
        ZET.append((s, EN[TAC[i]], "3-PT", v, v - 1.96 * se, v + 1.96 * se))
    meta.append({"风格": s, "队": G, "球队—场次": n})

DEL = pd.DataFrame(DEL, columns=["风格", "战术", "delta", "lo", "hi", "se"])
ZET = pd.DataFrame(ZET, columns=["风格", "战术", "区域", "zeta", "lo", "hi"])
DEL.to_csv(os.path.join(RQ3, "rq31_delta_by_style.csv"), index=False, encoding="utf-8-sig")
ZET.to_csv(os.path.join(RQ3, "rq31_zeta_by_style.csv"), index=False, encoding="utf-8-sig")
print(pd.DataFrame(meta).to_string(index=False))
print(DEL.pivot(index="战术", columns="风格", values="delta").round(2).to_string())
""")

md(r"""
## 4　图 A：战术效应 δ\*（每组一个点，95% CI）

每行一个战术，三种风格并排；空心点表示区间跨 0。
""")

code(r"""
order = DEL.groupby("战术")["delta"].mean().sort_values(ascending=False).index.tolist()
STY3 = ["挡拆驱动", "无球联动", "转换单打"]
fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True,
                         gridspec_kw={"wspace": 0.08})
lo_all, hi_all = DEL["lo"].min(), DEL["hi"].max()
pad = (hi_all - lo_all) * 0.04
for ax, sname in zip(axes, STY3):
    sub = DEL[DEL["风格"] == sname].set_index("战术").loc[order[::-1]]
    ypos = np.arange(len(order))
    sig = (sub["lo"] > 0) | (sub["hi"] < 0)
    ax.hlines(ypos, sub["lo"], sub["hi"], color=COL[sname], lw=1.1, alpha=0.9, zorder=2)
    ax.scatter(sub["delta"], ypos, s=17,
               facecolor=[COL[sname] if v else "white" for v in sig],
               edgecolor=COL[sname], linewidth=0.8, zorder=3)
    ax.axvline(0, color="#1F2933", lw=0.9, zorder=1)
    ax.set_xlim(lo_all - pad, hi_all + pad)
    ax.set_title(STYLE_EN[sname], loc="left", fontsize=7.6, pad=6,
                 color="#4B5563", fontweight="bold")
    ax.set_xlabel("δ* (points per +1 within-team SD)", fontsize=7.2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
axes[0].set_yticks(np.arange(len(order)))
axes[0].set_yticklabels(order[::-1], fontsize=7.0)
axes[0].set_ylim(-0.7, len(order) - 0.3)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(RQ3, f"fig_rq31_delta.{ext}"))
plt.close(fig)
""")

md(r"""
## 5　图 B：战术×位置 ζ（每组一个点，95% CI）

三区并排（篮下 / 中距 / 三分）。三分是参照区，逐行由 −(篮下+中距) 推得，SE 用协方差算，不端点相加。
""")

code(r"""
zones = ["RIM", "MID-RANGE", "3-PT"]
tit = ["RIM", "MID-RANGE", "3-PT (implied, reference)"]
STY3 = ["挡拆驱动", "无球联动", "转换单打"]
OFF3 = {"挡拆驱动": 0.32, "无球联动": 0.0, "转换单打": -0.32}
ni = len(order)
fig, axes = plt.subplots(1, 3, figsize=(8.4, 5.3), sharey=True,
                         gridspec_kw={"wspace": 0.08})
for ax, zn, ttl in zip(axes, zones, tit):
    sub = ZET[ZET["区域"] == zn]
    lo, hi = sub["lo"].min(), sub["hi"].max()
    pad = (hi - lo) * 0.04
    for i, t in enumerate(order):
        base = (ni - 1 - i) * 3
        if i % 2 == 0:
            ax.axhspan(base - 1.35, base + 1.35, color="#F7F8FA", zorder=0)
        for sname in STY3:
            r = sub[(sub["风格"] == sname) & (sub["战术"] == t)].iloc[0]
            y = base + OFF3[sname]
            sig = (r["lo"] > 0) or (r["hi"] < 0)
            ax.plot([r["lo"], r["hi"]], [y, y], color=COL[sname], lw=0.85, alpha=0.9, zorder=2)
            ax.plot(r["zeta"], y, "o", ms=2.7, mfc=COL[sname] if sig else "white",
                    mec=COL[sname], mew=0.7, zorder=3)
    ax.axvline(0, color="#1F2933", lw=0.9, zorder=1)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_title(ttl, loc="right", fontsize=7.6, pad=5, color="#4B5563", fontweight="bold")
    ax.set_xlabel("ζ (points per +1 within-team SD)", fontsize=7.2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
axes[0].set_yticks([(ni - 1 - i) * 3 for i in range(ni)])
axes[0].set_yticklabels(order[::-1], fontsize=6.8)
axes[0].set_ylim(-2.4, (ni - 1) * 3 + 2.4)
axes[2].set_facecolor("#F5F6F8")
fig.legend(handles=[Line2D([], [], marker="o", ls="none", ms=3.6, mfc=COL[s], mec=COL[s],
                           label=STYLE_EN[s]) for s in STY3],
           loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False, fontsize=6.6)
fig.subplots_adjust(bottom=0.20)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(RQ3, f"fig_rq31_zeta.{ext}"))
plt.close(fig)
""")

md(r"""
## 6　怎么读

1. **看方向一致性，不看绝对大小**：每组 6–7 队、239–284 条球队—场次，OLS 未收缩，点估计与区间都比主模型更"跳"；
   同一战术在三种风格下同号、且至少两组区间不含 0，才算跨风格一致。
2. **三分列**只作参照：ζ(3-PT) = −(篮下+中距)，它的"显著性"由另外两格决定，不能当第三条独立证据。
3. 与主模型对照：主模型（全样本贝叶斯）δ\* 见主稿表 3；这里是分层重估，**数值不可并列**，
   只回答"方向会不会因风格而翻转"。
""")

nb = nbf.v4.new_notebook(cells=CELLS, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})

# 沙箱里起不了 Jupyter kernel（SetFileSecurity 被拒），改为进程内执行单元、手工挂输出。
import base64, contextlib, io as _io
import matplotlib.pyplot as _plt

ns = {"__name__": "__main__"}
captured = []
real_close = _plt.close


def fake_close(fig=None):
    nums = [fig.number] if fig is not None else _plt.get_fignums()
    for n_ in nums:
        f = _plt.figure(n_)
        bio = _io.BytesIO()
        f.savefig(bio, format="png", dpi=150)
        captured.append(bio.getvalue())
    real_close(fig)


for c in nb.cells:
    if c.cell_type != "code":
        continue
    _plt.close = fake_close
    buf = _io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(c.source, "<cell>", "exec"), ns)
    finally:
        _plt.close = real_close
    outs = []
    if buf.getvalue():
        outs.append(nbf.v4.new_output("stream", name="stdout", text=buf.getvalue()))
    for png in captured:
        outs.append(nbf.v4.new_output(
            "display_data",
            data={"image/png": base64.b64encode(png).decode("ascii"), "text/plain": "<Figure>"}))
    captured.clear()
    c.outputs = outs
    if buf.getvalue():
        print(buf.getvalue().splitlines()[-1][:100])

nbf.write(nb, NB_PATH)
print("written + executed", NB_PATH)
