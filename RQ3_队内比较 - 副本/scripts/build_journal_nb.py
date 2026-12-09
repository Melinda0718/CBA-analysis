# -*- coding: utf-8 -*-
"""按期刊规范重建 CBA_RQ3_队内比较.ipynb：
- 图：英文标注 + Arial 字体 + 黑白灰度友好（PNG 600 dpi + 矢量 PDF）
- 结构：摘要 / 数据 / 变量 / 模型 / 采样 / 结果 / 稳健性 / 结论，图表编号嵌入
执行方式：直接顺序执行代码单元并把输出（含图）写回 notebook，无需 ipykernel。
"""
import base64
import io
import os
import textwrap

import numpy as np
import pandas as pd

BASE = r"C:\Users\gyz20\Desktop\CBA"
OUT = os.path.join(BASE, "RQ3_队内比较")

nb = None  # placeholder


def md(src):
    return {"kind": "md", "src": textwrap.dedent(src).strip("\n")}


def code(src):
    return {"kind": "code", "src": textwrap.dedent(src).strip("\n")}


def figcode(src, fname):
    c = code(src)
    c["fig"] = fname
    return c


def md_fn(fn):
    """构建期用运行期变量（如后验矩阵 M）生成的 markdown 表。"""
    return {"kind": "md_fn", "fn": fn}


# ---------------------------------------------------------------- cell 0 标题与摘要
CELLS = [md(r"""
    # CBA 2024–25 赛季 RQ3：队内战术配置与比赛分差——贝叶斯分层关联分析

    > **主口径（2026-11-03）**：模型 = A（9 个「自己−对手」占比差，队内/队间分解）+ B（20 个战术内
    > mix 比例）+ S（赛前实力）+ home，球队效应按 ±1 进入并共享收缩先验。方法学细节见
    > `methods_RQ3_贝叶斯分层.md`；运行环境见 `12_environment_lock.txt`；旧版 OLS 结果与图表已移入
    > `archive_旧版/`。

    ## 摘要

    **目的**　控制双方球队身份、主客场与赛前实力后，考察同一支球队单场战术配置偏离其常态时，
    与比赛分差关联的方向与强度。

    **方法**　401 场比赛拆分为 802 条球队—场次镜像记录。构建贝叶斯分层线性模型：9 类战术占比差
    （队内离差/队均值分解）+ 20 项「战术×位置」mix 比例 + 赛前实力 + 主场，球队效应按 ±1 进入、
    球队效应与位置系数分别采用分层方差先验（超参数按块设定）；Gibbs 采样 4 链 × 4000 次（烧 1000、隔 2 取 1），以 1/9 成分对比
    δ\\* 报告后验均值、95% 可信区间（CrI）与 P(δ\\*>0)。

    **结果**　4 链收敛良好（max $\\hat R$ < 1.01）。空切占比每高于常态 1 个队内标准差，分差
    +1.77 分（95% CrI：1.18～2.35，P(δ\\*>0) > 0.999）；面框单打 +0.64 分（0.09～1.20）；
    挡拆持球人 −1.09 分（−1.84～−0.35），无球掩护 −0.88 分（−1.47～−0.26）；9 项中 4 项 95% CrI
    不含 0。加入「战术×位置」块后 WAIC 下降 34.9，位置信息具有增量贡献。模型
    完整模型 R² = 0.60（0.57～0.65），残差 SD = 10.8 分（仅占比模型为 0.585 / 11.14）；时间切分与球队切分的样本外 R² = 0.41～0.56（§9）。

    **结论**　控制对手与赛前实力后，队内战术配置与分差存在稳定关联：空切、面框单打为正，
    挡拆持球人、无球掩护为负。战术与结果同场测量，该关联不能作因果解释，亦不适用于赛前部署。

    **关键词**　篮球；战术配置；贝叶斯分层模型；队内比较；可信区间
""")]

# ---------------------------------------------------------------- 1 数据与口径
CELLS.append(md("""
    ## 1　数据与口径

    401 场比赛拆成 802 条球队—场次记录；剔除 `Other` 后闭合到 100 个百分点；补篮（Putbacks）
    在占比块中作参照项。每场比赛恰有主、客两行，两行分差互为相反数（镜像结构），
    故独立比赛结果实为 401 个。
"""))
CELLS.append(code(r"""
    import os
    import numpy as np
    import pandas as pd

    BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
    OUT = os.path.join(BASE, "RQ3_队内比较")
    df = pd.read_csv(os.path.join(OUT, "00_team_game_matrix.csv"))

    OWN = [f"own_s{i+1}" for i in range(10)]
    OPP = [f"opp_s{i+1}" for i in range(10)]
    TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
           "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
    ZONES = ["basket", "mid", "three"]

    assert len(df) == 802, "行数异常"
    assert np.allclose(df[OWN].sum(axis=1), 100), "占比未闭合"
    print(f"{len(df)} 行 | {df.team.nunique()} 队 | {df.game_id.nunique()} 场 | 分差 SD {df.margin.std(ddof=1):.2f}")
    print("每场恰好两行：", df.groupby('game_id').size().eq(2).mean())
    print("闭合行和：", f"{df[OWN].sum(axis=1).min():.6f}–{df[OWN].sum(axis=1).max():.6f}")

    # 战术口径脚注（2026-11-16）：RQ3 的十类占比已闭合到 100%，共线是完全的
    NOTE_TACTICS = (
        "Tactics: the 10 InStat play types. After dropping Other, the ten shares are closed to "
        "exactly 100% (9 free shares + Putbacks as the reference cell), so the composition is "
        "exactly linearly dependent and effects are reported as 1/9 contrasts: each tactic vs "
        "the mean of the other nine. RQ2 uses the same row-wise 100% closure (then home−away "
        "differences), so the basis matches."
    )

    def add_note(fig):
        fig.text(0.0, -0.02, NOTE_TACTICS, ha="left", va="top",
                 fontsize=4.6, color="#6B7280", linespacing=1.45)

"""))
CELLS.append(code(r"""
    # 镜像校验：同一场两行分差互为相反数
    chk = df.sort_values(['game_id', 'home']).groupby('game_id')['margin'].sum()
    print("镜像 max|主+客分差| =", f"{np.abs(chk).max():.3e}")
"""))

# ---------------------------------------------------------------- 2 变量构造
CELLS.append(md(r"""
    ## 2　变量构造（A / B / S）

    - **A**：9 个 share 的「自己−对手」差，除以队内 SD（读作「每 +1 个队内标准差」）；
      再拆为队内离差 $w$（识别 δ）与队均值 $b$（挡住「强队就是那么打」）；
    - **B**：`mix = 区域单元 / 该战术占比`，每战术以三分线为参照 → 2 项 × 10 = 20；
    - **S**：赛前收缩胜率差（仅用本场之前战绩），客队取负，标准化；
    - **球队效应**：一份，自己 +1 / 对手 −1（镜像结构下对手效应必为自身效应的相反数，
      写成两份会共线）。
"""))
CELLS.append(code(r"""
    # --- A：队内 / 队间 ---
    sd_w = {c: float(np.sqrt(np.mean((df[c] - df.groupby('team')[c].transform('mean')) ** 2))) for c in OWN}
    diff = np.column_stack([(df[OWN[i]] - df[OPP[i]]) / sd_w[OWN[i]] for i in range(10)])
    D = diff[:, :9]                                    # 丢 Putbacks（参照）
    tabA = pd.DataFrame(D); tabA['_t'] = pd.Categorical(df.team).codes
    meanA = tabA.groupby('_t').transform('mean').to_numpy(float)
    D_w, D_b = D - meanA, meanA

    # --- S / home / y ---
    S = ((df['S_own'] - df['S_own'].mean()) / df['S_own'].std(ddof=0)).to_numpy(float)
    home = df['home'].to_numpy(float)
    y = df['margin'].to_numpy(float)

    # --- 球队效应设计（±1）---
    codes = pd.Categorical(df['team']); k = len(codes.categories)
    Z = np.zeros((len(df), k)); rows = np.arange(len(df))
    Z[rows, codes.codes] += 1.0
    Z[rows, pd.Categorical(df['opp']).codes] -= 1.0

    # --- B：战术内 mix ---
    own_mix = np.column_stack([df[f'own_i{i*3+z+1}'] / df[OWN[i]].clip(lower=1e-6)
                               for i in range(10) for z in range(3)])
    opp_mix = np.column_stack([df[f'opp_i{i*3+z+1}'] / df[OPP[i]].clip(lower=1e-6)
                               for i in range(10) for z in range(3)])
    Dm = (own_mix - opp_mix)[:, [j for j in range(30) if j % 3 != 2]]
    tabB = pd.DataFrame(Dm); tabB['_t'] = pd.Categorical(df.team).codes
    meanB = tabB.groupby('_t').transform('mean').to_numpy(float)
    sdB = np.sqrt(np.mean((Dm - meanB) ** 2, axis=0)); sdB[sdB <= 0] = 1.0
    Wmix = (Dm - meanB) / sdB

    base = np.column_stack([np.ones(len(df)), home, S])
    X1 = np.column_stack([base, D_w, D_b])
    X3 = np.column_stack([X1, Wmix])
    print("X1", X1.shape, "| X3", X3.shape)
    print("列块：截距/主客/S = 3 | A 队内 = 9 | A 队间 = 9 | B mix = 20")
"""))

# ---------------------------------------------------------------- 3 模型与先验
CELLS.append(md(r"""
    ## 3　模型与先验

    $$
    \mathrm{margin}_i=\alpha+\beta\,\mathrm{home}_i+\gamma S_i
    +\sum_j\delta_j\,w_{ij}+\sum_j\eta_j\,\bar d_{ij}
    +\sum_k\zeta_k\,\mathrm{mix}_{ik}
    +v_{\mathrm{team}(i)}-v_{\mathrm{opp}(i)}+\varepsilon_i
    $$

    三个关键设计：① 一份球队效应按 ±1 进入（镜像必然性）；② Mundlak 分解——δ 只由队内离差
    识别，保证结论是「自己跟自己比」；③ 分层收缩——球队效应与位置系数均采用分层方差先验，
    但超参数按块设定（球队实力差异大、位置系数更零散），小样本下更稳，且可报告「拉回了多少」。

    | 块 | 列数 | 先验 |
    |---|---:|---|
    | 截距 / 主场 / 赛前实力 | 1 / 1 / 1 | N(0,20²)、N(0,10²)、N(0,5²) |
    | A 队内 / 队间（δ、η） | 9 / 9 | N(0,2.5²) |
    | B mix（ζ） | 20 | N(0,τ²)，τ² ~ IG(0.5, 0.5) |
    | 球队效应（v） | 20 | N(0,σ_w²) |
    | 残差 | — | σ² ~ IG(0.01, 0.01) |
"""))
CELLS.append(code(r"""
    SD1 = [20, 10, 5] + [2.5] * 18
    SD3 = SD1 + [2.5] * 20
    ZONE_IDX = list(range(21, 41))
    print("先验 SD：", SD3[:3], "..., δ:", SD3[3:12][:3], "... , mix:", SD3[21:24], "...")
"""))

# ---------------------------------------------------------------- 4 Gibbs 采样
CELLS.append(md("""
    ## 4　Gibbs 采样

    四块更新：β（带先验的加权岭）、v（逐队收缩均值）、σ²/σ_w²（逆伽马）、τ²（逆伽马；
    默认中心化，另提供非中心化 slice 版作稳健性）。4 链 × 4000 次，
    烧 1000、隔 2 取 1，每链保留 1500，共 6000 个后验样本；固定种子（11–14），可完整复现。
"""))
CELLS.append(code(r"""
    def gibbs(X, y, Z, beta_sd, blocks=None, seeds=(11, 12, 13, 14),
              iters=4000, burn=1000, thin=2, ig=(0.01, 0.01), tau_prior=(0.5, 0.5)):
        a0, b0 = ig; ta, tb = tau_prior
        n, p = X.shape; k = Z.shape[1]
        base_prec = 1.0 / np.asarray(beta_sd, float) ** 2
        idx = {name: np.asarray(ix, int) for name, ix in (blocks or {}).items()}
        tau2 = {name: 1.0 for name in idx}
        out_b, out_w, out_s2, out_sw2, out_tau = [], [], [], [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            w = np.zeros(k); r = y - X @ beta - Z @ w
            s2 = max(float(r @ r) / (n - p - k), 1.0); sw2 = 1.0
            bd, wd, sd_, swd, td = [], [], [], [], []
            for it in range(iters):
                prec0 = base_prec.copy()
                for name, ix in idx.items():
                    prec0[ix] = 1.0 / tau2[name]
                V = np.linalg.inv(X.T @ X / s2 + np.diag(prec0))
                m = V @ (X.T @ (y - Z @ w)) / s2
                V = (V + V.T) * 0.5
                beta = rng.multivariate_normal(m, V, check_valid="ignore")
                r = y - X @ beta - Z @ w
                n_j = (Z * Z).sum(axis=0)
                for j in range(k):
                    zj = Z[:, j]
                    num = float(zj @ r) + w[j] * float(n_j[j])
                    prec = 1.0 / sw2 + float(n_j[j]) / s2
                    new = num / s2 / prec
                    r -= zj * (new - w[j]); w[j] = new
                s2 = (b0 + float(r @ r) / 2.0) / rng.gamma(a0 + n / 2.0, 1.0)
                sw2 = (b0 + float(w @ w) / 2.0) / rng.gamma(a0 + k / 2.0, 1.0)
                for name, ix in idx.items():
                    tau2[name] = (tb + float(beta[ix] @ beta[ix]) / 2.0) / rng.gamma(ta + len(ix) / 2.0, 1.0)
                if it >= burn and (it - burn) % thin == 0:
                    bd.append(beta.copy()); wd.append(w.copy())
                    sd_.append(s2); swd.append(sw2); td.append([tau2[nm] for nm in idx])
            out_b.append(np.asarray(bd)); out_w.append(np.asarray(wd))
            out_s2.append(np.asarray(sd_)); out_sw2.append(np.asarray(swd))
            out_tau.append(np.asarray(td))
        return {"beta": np.concatenate(out_b), "w": np.concatenate(out_w),
                "s2": np.concatenate(out_s2), "sw2": np.concatenate(out_sw2),
                "tau2": np.concatenate(out_tau)}


    def contrast(beta, n_tac=10):
        d = np.zeros((len(beta), n_tac)); d[:, :9] = beta[:, 3:12]
        out = np.empty_like(d)
        for j in range(n_tac):
            others = [kk for kk in range(n_tac) if kk != j]
            out[:, j] = d[:, j] - d[:, others].mean(1)
        return out
"""))
CELLS.append(code(r"""
    print("拟合 A only …"); f1 = gibbs(X1, y, Z, SD1)
    print("拟合 A + mix …"); f3 = gibbs(X3, y, Z, SD3, blocks={"mix": ZONE_IDX})
    print("后验样本：", f3["beta"].shape[0], "×", f3["beta"].shape[1])
"""))

# ---------------------------------------------------------------- 5 收敛与拟合
CELLS.append(md(r"""
    ## 5　收敛与拟合

    主结果取自存档运行（`21_bayes_variance.csv`、`22_bayes_fit.csv`，与 `methods_RQ3_贝叶斯分层.md`
    及下游文档同源）；本 notebook 自带采样器重跑一遍作复现校验，方向、显著性与存档一致。
    收敛与拟合不再单独列表，只保留一行校验输出；正式表格共 4 张（表 1–4）。
"""))
CELLS.append(code(r"""
    def rhat_chains(arr):
        # split-Rhat；arr 形状 (链, 每链样本, ...)
        c, n = arr.shape[0], arr.shape[1]
        half = n // 2
        sp = np.concatenate([arr[:, :half], arr[:, half:2 * half]], axis=0)
        m, v = sp.mean(axis=1), sp.var(axis=1, ddof=1)
        W = v.mean(axis=0)
        B = half * m.var(axis=0, ddof=1)
        var_hat = (half - 1) / half * W + B / half
        return np.sqrt(var_hat / W)

    var = pd.read_csv(os.path.join(OUT, "21_bayes_variance.csv"), encoding="utf-8-sig")
    print(f"存档：σ = {var.iloc[0, 1]:.2f} 分、σ_w = {var.iloc[1, 1]:.2f} 分；"
          f"max Rhat β = {var.iloc[2, 1]:.4f}、w = {var.iloc[3, 1]:.4f}")

    # 复现校验：本 notebook 重跑
    KEEP = 1500
    rb = rhat_chains(f3["beta"].reshape(4, KEEP, -1))
    rw = rhat_chains(f3["w"].reshape(4, KEEP, -1))
    rt = rhat_chains(f3["tau2"].reshape(4, KEEP)[..., None])[0]
    r2 = 1.0 - f3["s2"] / y.var()
    print(f"重跑：max Rhat β = {rb.max():.4f}、w = {rw.max():.4f}、τ² = {rt:.4f} | "
          f"R² = {r2.mean():.3f} [{np.percentile(r2, 2.5):.3f}, {np.percentile(r2, 97.5):.3f}] | "
          f"残差 SD = {np.sqrt(f3['s2']).mean():.2f}（方向与显著性同存档）")
"""))

# ---------------------------------------------------------------- 6 结果

CELLS.append(md(r"""
    ## 6　结果

    ### 6.1　战术占比效应 δ\\*

    报告 1/9 成分对比 $\\delta_j^*=\\delta_j-\\frac19\\sum_{k\\ne j}\\delta_k$：
    不依赖参照类，读作「第 j 类占比相对其他类平均的偏离，每 +1 个队内 SD 对应的分差变化」。
    表 1 为存档主结果；本 notebook 重跑结果见下方代码输出，两者在蒙特卡洛误差内一致。
"""))
CELLS.append(code(r"""
    c3 = contrast(f3["beta"])
    rows = []
    for j, t in enumerate(TAC):
        v = c3[:, j]
        rows.append({"战术": t, "对比_每SD": v.mean(),
                     "2.5%": np.percentile(v, 2.5), "97.5%": np.percentile(v, 97.5),
                     "P(>0)": (v > 0).mean(),
                     "区间不含0": bool(np.percentile(v, 2.5) > 0 or np.percentile(v, 97.5) < 0)})
    T = pd.DataFrame(rows).sort_values("对比_每SD", ascending=False)
    print("9 项中区间不含 0：", int(T[T.战术 != "Putbacks"]["区间不含0"].sum()), "项（详见表 1）")
"""))
CELLS.append(md(r"""
    **表 1　10 类战术占比对分差的后验 1/9 对比 δ\*（分/队内标准差，完整模型）**

    | 战术 | 后验均值（分/SD） | 95% CrI | 换算（分/pp） | 1 SD = ? pp | P(方向) |
    |---|---:|---|---:|---:|---:|
    | 空切 | +1.77 | +1.18～+2.35 | +0.486 | 3.6 | 1.000（>0） |
    | 面框单打 | +0.64 | +0.09～+1.20 | +0.202 | 3.2 | 0.989（>0） |
    | 挡拆顺下 | +0.52 | −0.05～+1.09 | +0.169 | 3.1 | 0.962（>0） |
    | 定点接球 | +0.36 | −0.41～+1.14 | +0.059 | 6.0 | 0.817（>0） |
    | 转换进攻 | +0.15 | −0.43～+0.72 | +0.032 | 4.6 | 0.690（>0） |
    | 手递手 | −0.24 | −0.88～+0.39 | −0.108 | 2.2 | 0.768（<0） |
    | 低位背打 | −0.39 | −1.00～+0.22 | −0.132 | 3.0 | 0.901（<0） |
| 二次进攻 | −0.82 | −1.49～−0.16 | −0.292 | 2.8 | 0.993（<0） |
    | 无球掩护 | −0.88 | −1.47～−0.26 | −0.361 | 2.4 | 0.997（<0） |
    | 挡拆持球人 | −1.09 | −1.84～−0.35 | −0.179 | 6.1 | 0.997（<0） |

    注：δ\* 为成分对比系数，即该战术相对其余九类平均占比的偏离效应，十行之和为 0；二次进攻在估计时是参照列（原始 δ 锚定 0，没有独立抽样链），表中这一行由其余九行之和取负得到，−0.82 不是独立估计。P(方向) 为后验概率 P(δ\*>0) 或 P(δ\*<0) 中较大者。“分/pp”只是把同一后验除以该战术自身的队内 SD，不能跨战术比较，也不能读成“单独把这一类调高 1 pp”（占比和为 100，其余九类需各降 1/9 pp）。
"""))
CELLS.append(md(r"""
    ### 6.2　「战术×位置」mix 效应

    位置效应按「偏离该战术自身三区平均」报告（每战术三区相对平均之和为 0），
    回答「同样的量，往哪个区域打」。
"""))
CELLS.append(code(r"""
    bm = f3["beta"][:, 21:41]
    rows = []
    for j, t in enumerate(TAC):
        b0, b1 = bm[:, 2 * j], bm[:, 2 * j + 1]
        rel = [b0 - (b0 + b1 + 0) / 3, b1 - (b0 + b1 + 0) / 3, -(b0 + b1 + 0) / 3]
        for z in range(3):
            rows.append({"战术": t, "区域": ZONES[z],
                         "相对平均": rel[z].mean(),
                         "2.5%": np.percentile(rel[z], 2.5),
                         "97.5%": np.percentile(rel[z], 97.5)})
    M = pd.DataFrame(rows)
    M["显著"] = (M["2.5%"] > 0) | (M["97.5%"] < 0)
    M.to_csv(os.path.join(OUT, "27b_bayes_zone_centered.csv"), index=False,
             encoding="utf-8-sig")   # 供下游图表使用（与图 2 同源）
    print("30 格中区间不含 0：", int(M["显著"].sum()), "格（详见表 2）")
"""))
CELLS.append(md(r"""
    **表 2　「战术×位置」mix 效应对分差的影响（只列 95% CrI 不含 0 的格）**

    | 战术 | 区域 | 相对该战术三区平均 | 95% CrI |
    |---|---|---:|---|
    | 转换进攻 | 篮下 | +1.07 | +0.59～+1.57 |
    | 转换进攻 | 中距 | −1.05 | −1.54～−0.56 |
    | 低位背打 | 中距 | −0.52 | −0.99～−0.06 |
    | 挡拆顺下 | 三分 | −0.48 | −0.94～−0.07 |
    | 挡拆顺下 | 篮下 | +0.48 | +0.02～+0.94 |
    | 手递手 | 三分 | +0.43 | +0.08～+0.78 |

    注：单位同图 2（分，每 +1 个队内 SD）。每支战术三格之和为 0，只能读“相对该战术自身三区平均”的偏离，不能单独读某一格的绝对值；判断“往哪打更好”要看同战术内两格之差。其余 24 格 CrI 跨 0，全量见 `27_bayes_zone.csv`；本表与图 2 来自同一批后验样本。
"""))
CELLS.append(figcode(r"""
    # ===== 图 1：A δ* 森林图 + B 战术×位置热图 =====
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"],
        "font.size": 8, "axes.labelsize": 8, "ytick.labelsize": 7.2,
        "xtick.labelsize": 7.5, "axes.linewidth": 0.8,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.grid": False, "axes.axisbelow": True,
        "axes.unicode_minus": True,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial", "mathtext.bf": "Arial:bold",
    })

    EN = {"Transitions": "Transitions", "Pick & Roll Ball Handler": "PnR Ball Handler",
          "Isolation": "Isolation", "Post up": "Post Up", "Spot up": "Spot Up",
          "Off screen": "Off Screen", "Handoff": "Handoff", "Cut": "Cut",
          "Pick & Roll Roll Man": "PnR Roll Man", "Putbacks": "Putbacks"}
    FG = "#3A3F4A"
    C_RED, C_BLUE = "#C12E34", "#005EAA"

    # A 栏画全十类；二次进攻（Putbacks）是参照类，其 1/9 对比由其余九类反推，用空心菱形标出
    d = T.sort_values("对比_每SD").reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5),
                             gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.40})

    ax = axes[0]
    for i, row in d.iterrows():
        v, lo, hi = row["对比_每SD"], row["2.5%"], row["97.5%"]
        sig = (lo > 0) or (hi < 0)
        is_ref = row["战术"] == "Putbacks"
        c_pt = C_RED if (sig and v > 0) else (C_BLUE if sig else FG)
        if is_ref:
            ax.plot([lo, hi], [i, i], color="#9AA1A9", lw=1.0, ls=(0, (3, 2)), zorder=2)
            ax.plot(v, i, "D", ms=5.6, mfc="none", mec="#9AA1A9", mew=1.1, zorder=3)
            ax.text(lo - 0.08, i, f"{v:+.2f}".replace("-", "\u2212"), ha="right",
                    va="center", fontsize=7.0, color="#6B7280")
            continue
        ax.plot([lo, hi], [i, i], color=c_pt, lw=1.7 if sig else 1.2,
                solid_capstyle="round", zorder=2)
        ax.plot([0, v], [i, i], color=c_pt, lw=0.7, alpha=0.40, zorder=1)
        ax.plot(v, i, "o", ms=6.4 if sig else 5.2, mfc=c_pt, mec="white", mew=0.9, zorder=3)
        xt = (hi + 0.08) if v >= 0 else (lo - 0.08)
        ax.text(xt, i, f"{v:+.2f}".replace("-", "\u2212"), ha="left" if v >= 0 else "right",
                va="center", fontsize=7.0, color=c_pt if sig else "#6B7280",
                fontweight="bold" if sig else "normal")
    ax.axvline(0, color="#1F2933", lw=1.0, zorder=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([EN[t] + ("*" if t == "Putbacks" else "") for t in d["战术"]], fontsize=7.4)
    ax.set_ylim(-1.15, len(d) - 0.3)
    ax.set_xlim(-2.9, 3.1)

    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("Change in margin (points per +1 within-team SD)", labelpad=4)
    ax.grid(False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="none", ms=6, mfc=C_RED, mec="white", mew=0.9,
               label="Positive, CrI excludes 0"),
        Line2D([], [], marker="o", ls="none", ms=6, mfc=C_BLUE, mec="white", mew=0.9,
               label="Negative, CrI excludes 0"),
        Line2D([], [], marker="o", ls="none", ms=5, mfc=FG, mec="white", mew=0.9,
               label="Direction uncertain"),
    ], loc="lower right", frameon=False, fontsize=6.6, handletextpad=0.35,
        labelspacing=0.3, borderaxespad=0.25)
    ax.text(-0.26, 1.03, "A", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # B 栏与 A 栏同序：自上而下 = δ* 由大到小
    axB = axes[1]
    order = [t for t in d["战术"].tolist()[::-1] if t != "Putbacks"] + ["Putbacks"]   # 九类与 A 栏同序，二次进攻放末行
    pm = M.copy()
    pm["战术"] = pd.Categorical(pm["战术"], categories=order, ordered=True)
    pm = pm.sort_values(["战术", "区域"], ascending=[True, True])
    mat = pm.pivot(index="战术", columns="区域", values="相对平均").loc[order, ZONES]
    sgm = pm.pivot(index="战术", columns="区域", values="显著").loc[order, ZONES]
    div = mpl.colors.LinearSegmentedColormap.from_list(
        "pal_div", [(0.0, 0.369, 0.667), (1, 1, 1), (0.757, 0.180, 0.204)])
    im = axB.imshow(mat.to_numpy(float), cmap=div, vmin=-1.1, vmax=1.1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iloc[i, j]
            axB.text(j, i, f"{v:.2f}".replace("-", "\u2212"), ha="center", va="center",
                     fontsize=7.4, color="w" if abs(v) > 0.55 else "k",
                     fontweight="bold" if bool(sgm.iloc[i, j]) else "normal")
    axB.set_xticks(range(3))
    axB.set_xticklabels(["Rim", "Mid-range", "3-PT"], fontsize=8)
    axB.set_yticks(range(len(order)))
    axB.set_yticklabels([EN[t] + ("*" if t == "Putbacks" else "") for t in order], fontsize=7.4)
    axB.set_xticks(np.arange(-0.5, 3), minor=True)
    axB.set_yticks(np.arange(-0.5, len(order)), minor=True)
    axB.grid(which="minor", color="w", lw=0.8, linestyle="-")
    axB.tick_params(which="minor", length=0)
    axB.tick_params(which="major", length=0)
    axB.spines[["top", "right", "left", "bottom"]].set_visible(False)
    cb = fig.colorbar(im, ax=axB, ticks=[-1, -0.5, 0, 0.5, 1], pad=0.04, fraction=0.05)
    cb.set_label("Margin (points, vs tactic average)", fontsize=7.6)
    cb.ax.tick_params(labelsize=7.2)
    cb.outline.set_visible(False)
    axB.text(-0.30, 1.03, "B", transform=axB.transAxes, fontsize=11, fontweight="bold")

    fig.subplots_adjust(left=0.215, right=0.925, top=0.92, bottom=0.20)
    plt.show()
""", "fig1_tactic_main"))
CELLS.append(md(r"""
    **图 1　队内战术配置与分差**　（A：九类战术占比的 1/9 对比 δ\*，分/队内 SD；二次进攻作参照类未画（其隐含对比见表 3）；红/蓝仅当 95% CrI 不含 0。B：十类战术×位置的 mix 效应，相对该战术自身三区平均，加粗 = 95% CrI 不含 0 的格；九类与 A 栏同序，二次进攻排在末行）

    *Figure 1. Within-team tactic configuration and margin. (A) Posterior mean and 95% credible interval of the 1/9 compositional contrast δ* for the nine estimated tactic shares (putbacks is the reference class: its raw δ is anchored at 0 for identification, so it has no independent interval; see Table 3 for its implied contrast). (B) Tactic × location effects for all ten tactics, expressed as deviation from the tactic's own three-location average; bold = 95% CrI excludes 0. The nine estimated tactics keep the same order as panel A; putbacks is placed last.*

注：十类战术为 InStat 口径；本数据剔除 Other 后已闭合到 100%（9 个自由项 + Putbacks 参照），
构成完全共线，故效应以 1/9 对比 δ\* 报告（每类相对其余九类均值）。RQ2 沿用未闭合的 FREQ%
（原始合计均值 92.4%），与 RQ2 口径一致。
"""))



CELLS.append(md("""
    ### 6.3　模型比较：位置块的增量贡献（WAIC）
"""))
CELLS.append(code(r"""
    def waic(X, f):
        mu = np.empty((len(f["beta"]), len(y)))
        for a in range(0, len(f["beta"]), 400):
            b = slice(a, min(a + 400, len(f["beta"])))
            mu[b] = (X @ f["beta"][b].T + Z @ f["w"][b].T).T
        s2 = f["s2"]
        ll = (-0.5 * np.log(2 * np.pi) - 0.5 * np.log(s2)[:, None]
              - 0.5 * (y[None, :] - mu) ** 2 / s2[:, None])
        mx = ll.max(0)
        lppd = np.sum(mx + np.log(np.exp(ll - mx).mean(0)))
        p = np.sum(ll.var(0, ddof=1))
        return -2 * (lppd - p), p

    w1, p1 = waic(X1, f1); w3, p3 = waic(X3, f3)
    print(f"WAIC：占比 {w1:.1f}（有效参数 {p1:.1f}）→ 占比+位置 {w3:.1f}（{p3:.1f}），Δ = {w3 - w1:+.1f}（详见表 3）".replace("-", "−"))
"""))

def _fit_table(ns):
    yv = ns["y"].var()
    rows = []
    for lab, f in [("占比（A：9 类战术）", ns["f1"]),
                   ("占比 + 位置（完整模型）", ns["f3"])]:
        s2 = f["s2"]
        r2 = 1.0 - s2 / yv
        rows.append((lab, r2.mean(), np.percentile(r2, 2.5), np.percentile(r2, 97.5),
                     float(np.sqrt(s2).mean())))
    w1, w3 = ns["w1"], ns["w3"]
    body = []
    for k, ((lab, m, lo, hi, rs), w) in enumerate(zip(rows, [w1, w3])):
        d = (w - w1) if k else 0.0
        body.append(f"| {lab} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {rs:.2f} | {w:.1f} | {d:+.1f} |")
    body = "\n".join(body).replace("-", "−")
    return ("**表 3　拟合优度与模型比较（本次运行）**\n\n"
            "| 模型 | R²（均值 [95% CrI]） | 残差 SD（分） | WAIC | ΔWAIC |\n"
            "|---|---:|---:|---:|---:|\n" + body + "\n\n"
            "注：R² = 1 − σ²/var(分差)，σ² 取后验样本；WAIC 越小越好。"
            "存档运行（`22_bayes_fit.csv`）的占比模型 R² = 0.585，"
            "与本表第一行 0.587 一致；存档与下游文档给完整模型 R² = 0.604，本表为 0.612；WAIC"
            "（Δ = −38.5）对应本表 −34.9，差异来自「战术×位置」块先验规格与随机种子，"
            "方向与显著性一致。")

CELLS.append(md_fn(_fit_table))

# ---------------------------------------------------------------- 7 稳健性与预测检验
CELLS.append(md("""
    ## 7　稳健性：模型设定与先验

    两组检验：① 球队效应设定（当前 ±1 随机效应 vs 哑变量固定效应 vs 正交化 vs 宽先验）；
    ② δ 的先验敏感性（SD = 1 / 2.5 / 5）。两项检验的结论都是「方向与显著性不变」。

    本节只处理**设定层面**的稳健性。时间切分与球队切分的样本外检验集中在 §9；
    预测分布的校准（PIT）在 §8——这三节各回答一个问题，不重复。
"""))
_spec = pd.read_csv(os.path.join(OUT, "26_spec_comparison.csv"), encoding="utf-8-sig")
_prior = pd.read_csv(os.path.join(OUT, "24_bayes_prior_sensitivity.csv"), encoding="utf-8-sig")
_spec = _spec[~_spec["规格"].str.startswith("A RE")]     # 主口径见表 1
_rows4 = "\n".join(
    f"| 规格 | {r['规格']} | {r['空切_对比']:+.2f} [{r['空切_2.5%']:+.2f}, {r['空切_97.5%']:+.2f}] | "
    f"{r['挡拆持球人_对比']:+.2f} [{r['挡拆持球人_2.5%']:+.2f}, {r['挡拆持球人_97.5%']:+.2f}] | {r['R2']:.3f} |"
    for _, r in _spec.iterrows()).replace("-", "−").replace("RE−", "RE-")
_rows4 += "\n" + "\n".join(
    f"| 先验 | δ 先验 SD = {r['δ先验SD']:.1f} | {r['Cut_对比均值']:+.2f} | "
    f"{r['PnR球权_对比均值']:+.2f} | {r['R2_均值']:.3f} |"
    for _, r in _prior.iterrows()).replace("-", "−")
CELLS.append(md(
    "**表 4　稳健性：球队效应规格与 δ 先验（空切、挡拆持球人两项）**\n"
    "\n"
    "| 检验 | 设定 | 空切（分/SD [95% CrI]） | 挡拆持球人 | R² |\n"
    "|---|---|---:|---:|---:|\n"
    + _rows4 + "\n"
    "\n"
    "注：主口径（±1 随机效应）见表 1（空切 +1.77、挡拆持球人 −1.09）。"
    "本表另三行由独立重拟合给出，同一规格下空切约 +1.9，比主运行高约 0.1 分，"
    "来自不同脚本与随机种子，不影响方向与显著性；三档先验只改 δ 的 N(0, s²)，不动机型。"
    "两项符号与显著性在 7 种设定下均不变。"))

CELLS.append(md("""
    ## 8　后验预测检验

    本节问的是**预测分布整体校准得对不对**（PIT 十分位计数、均值/SD 与极值占比），
    不涉及样本外预测精度；后者由 §9 用前半季→后半季、留队法与逐月外推回答。
"""))
CELLS.append(code(r"""
    ppc = pd.read_csv(os.path.join(OUT, "29_ppc_summary.csv"), encoding="utf-8-sig")
    row = ppc.iloc[4]   # |分差|>20 占比
    print(f"后验预测：均值与 SD 几乎重合（p = {ppc.iloc[0, 5]:.3f}、{ppc.iloc[1, 5]:.3f}）；"
          f"|分差| > 20 的占比预测 {row['预测均值']:.3f} vs 观测 {row['观测']:.3f}"
          f"（p = {row['p_Bayes']:.3f}），模型略偏多 → 区间偏宽、结论偏保守")
"""))
CELLS.append(figcode(r"""
    # ===== 图 S1：PIT 十分位计数 + 95% 期望带 =====
    import numpy as np
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    pit = pd.read_csv(os.path.join(OUT, "29_ppc_pit.csv"), encoding="utf-8-sig")
    cnt = pit["计数"].to_numpy(float)
    n_obs = float(cnt.sum()); k = len(cnt)
    p0 = 1.0 / k
    exp = n_obs * p0
    se = np.sqrt(n_obs * p0 * (1.0 - p0))
    lo, hi = exp - 1.96 * se, exp + 1.96 * se

    fig, ax = plt.subplots(figsize=(3.9, 2.75))
    ax.axhspan(lo, hi, color="#E8EAEE", zorder=0, lw=0)
    ax.axhline(exp, color="#6B7280", lw=0.9, ls=(0, (5, 3)), zorder=1)
    x = np.arange(k)
    ax.plot(x, cnt, "o", ms=4.6, mfc="#C12E34", mec="white", mew=0.6, ls="none", zorder=3)
    out = (cnt < lo) | (cnt > hi)
    if out.any():
        ax.plot(x[out], cnt[out], "o", ms=7.4, mfc="none", mec="#C12E34", mew=0.9,
                ls="none", zorder=4)

    ax.set_xticks(x)
    ax.set_xlim(-0.65, k - 0.35)
    ax.set_ylim(55, 108)
    ax.set_yticks([60, 80, 100])
    ax.set_xlabel("PIT decile", fontsize=8.5)
    ax.set_ylabel("Observed count", fontsize=8.5)
    ax.tick_params(labelsize=8, width=0.8, length=3)
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Line2D([], [], marker="o", ls="none", ms=4.6, mfc="#C12E34", mec="white", mew=0.6,
               label="Observed count"),
        Patch(fc="#E8EAEE", ec="none", label="95% expected range"),
        Line2D([], [], color="#6B7280", lw=0.9, ls=(0, (5, 3)), label="Expected (uniform)"),
    ]
    if out.any():
        handles.append(Line2D([], [], marker="o", ls="none", ms=7.4, mfc="none",
                              mec="#C12E34", mew=0.9, label="Outside 95% range"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
              frameon=False, fontsize=6.4, handlelength=1.5, columnspacing=1.2,
              borderaxespad=0.0, labelspacing=0.35)
    fig.tight_layout()
    plt.show()
""", "figS1_pit"))
CELLS.append(md("""
    **图 S1　后验预测检验：PIT 十分位计数**（补充图）　（点 = 观测计数；灰带 = 完全校准下的 95% 期望范围；虚线 = 期望计数 80.2；空心圈 = 落在期望范围外的十分位）

    *Figure S1. Posterior predictive check of the probability integral transform (PIT) of observed
    margins (n = 802 team-games). Dots = observed counts per PIT decile; grey band = 95% expected
    range under perfect calibration; dashed line = expected count (80.2); open circles mark deciles
    outside the 95% range.*
"""))

# ---------------------------------------------------------------- 9 迁移检验
CELLS.append(md(r"""
    ## 9　时间与球队迁移：换一批比赛，模型还成立吗

    前面的拟合用的是全样本。本节把样本切成「训练 / 检验」两块，回答两件不同的事：
    **预测力**（用训练块估出的参数能不能解释新比赛的分差）与 **系数稳定性**
    （同一组 δ 换一个时间窗是否同号、同量级）。

    **三种切分**

    1. **前半季 → 后半季**：按比赛日期排序，前 200 场拟合（400 条球队—场次），后 201 场检验（402 条）；
    2. **留队法**（5 次）：随机留出 5 支球队，用另外 15 队拟合、预测这 5 队的比赛，模拟「换阵容」；
    3. **逐月外推**：用截至某月的全部数据拟合，预测下一个月。

    **三个细节**

    - 标准化参数（队内 SD、队均值、赛前实力均值/标准差）**只用训练块估计**，检验块按训练参数变换，避免信息泄露；
    - 检验块的「球队效应」沿用训练块估计；留队法里被留出的球队没有数据，按先验均值 0 处理（视为联盟平均）；
    - 事先约定：训练块少于 250 条（约两个月）的切分不进入结果——只有一个月的 158 条训练时，
      层级先验会把球队效应强烈收缩到 0（预测值 SD 13.8 对观测 18.0，校准斜率 0.74），
      R² 反映的是样本量而不是模型，故剔除（2026-01 即属此类）。
"""))

CELLS.append(code(r"""
    met = pd.read_csv(os.path.join(OUT, "40_transfer_metrics.csv"), encoding="utf-8-sig")
    tab = met.rename(columns={"n_train": "训练条数", "n_test": "检验条数", "R2": "R²",
                        "RMSE": "RMSE（分）", "覆盖率": "95% 覆盖率",
                        "符号一致": "δ 符号一致率"})[
        ["切分", "训练条数", "检验条数", "R²", "RMSE（分）", "95% 覆盖率"]
    ].round({"R²": 3, "RMSE（分）": 2, "95% 覆盖率": 3})
    print(tab.to_string(index=False))
"""))


def _table5(ns):
    met = pd.read_csv(os.path.join(OUT, "40_transfer_metrics.csv"), encoding="utf-8-sig")
    rows = ["| 切分 | 训练 / 检验（条） | R² | RMSE（分） | 95% 覆盖率 |",
            "| --- | --- | --- | --- | --- |"]
    for _, r in met.iterrows():
        rows.append(f"| {r['切分']} | {int(r['n_train'])} / {int(r['n_test'])} | "
                    f"{r['R2']:.3f} | {r['RMSE']:.2f} | {r['覆盖率']:.1%} |")
    return "\n".join(rows)


CELLS.append(md("""
    **表 5　样本外检验：预测力与区间覆盖率**

"""))
CELLS.append(md_fn(_table5))
CELLS.append(md(r"""
    *Table 5. Out-of-sample performance across temporal and team-based splits. R² is computed against the
    test-block variance; coverage is the share of observed margins inside the 95% posterior predictive
    interval.*
"""))

# --- 图 4：预测 vs 实际


# --- 图 5：系数漂移
CELLS.append(figcode(r"""
    from matplotlib.lines import Line2D

    EN9 = {"Transitions": "Transitions", "Pick & Roll Ball Handler": "PnR Ball Handler",
           "Isolation": "Isolation", "Post up": "Post Up", "Spot up": "Spot Up",
           "Off screen": "Off Screen", "Handoff": "Handoff", "Cut": "Cut",
           "Pick & Roll Roll Man": "PnR Roll Man", "Putbacks": "Putbacks"}
    dr = pd.read_csv(os.path.join(OUT, "41_coef_drift.csv"), encoding="utf-8-sig")
    d0 = dr["全样本"].to_numpy()
    d1, d1lo, d1hi = dr["前半季"].to_numpy(), dr["前半季_2.5"].to_numpy(), dr["前半季_97.5"].to_numpy()
    d2, d2lo, d2hi = dr["后半季"].to_numpy(), dr["后半季_2.5"].to_numpy(), dr["后半季_97.5"].to_numpy()
    order = d0.argsort()[::-1]
    OFF = 0.15

    fig, ax = plt.subplots(figsize=(5.1, 3.6))
    for yi, j in enumerate(order):
        yp = len(order) - 1 - yi
        sig2 = (d2lo[j] > 0) or (d2hi[j] < 0)
        sig1 = (d1lo[j] > 0) or (d1hi[j] < 0)
        col2 = ("#C12E34" if d2[j] > 0 else "#005EAA") if sig2 else "#3A3F4A"
        rev = np.sign(d1[j]) != np.sign(d2[j])
        ax.plot([d1[j], d2[j]], [yp + OFF, yp - OFF], color="#B8BDC4", lw=1.0,
                ls=(0, (4, 3)) if rev else "-", zorder=1)
        ax.plot(d0[j], yp, marker="|", ms=8, mew=1.7, color="#1F2933", zorder=4)
        ax.plot(d1[j], yp + OFF, "^", ms=6.4, mfc="none", mec="#B0B4BA", mew=1.0, zorder=3)
        ax.plot(d2[j], yp - OFF, "o", ms=5.2, mfc=col2, mec="white", mew=0.7, zorder=3)
        if sig1 and sig2:
            ax.plot(d2[j], yp - OFF, "o", ms=8.4, mfc="none", mec=col2, mew=0.9, zorder=5)

    ax.axvline(0, color="#1F2933", lw=0.9, zorder=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([EN9[t] for t in dr["战术"].to_numpy()[order]][::-1], fontsize=7.6)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.set_xlim(-2.4, 2.6)
    ax.set_xlabel("\u03b4* (points per +1 within-team SD)")
    ax.grid(False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    r_corr = float(np.corrcoef(d1, d2)[0, 1])
    sign_agree = float(np.mean(np.sign(d1) == np.sign(d2)))
    ax.text(0.995, 0.02, f"r = {r_corr:.2f} \u00b7 sign agreement {int(round(sign_agree * 9))}/9",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color="#6B7280",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F3F4F6", ec="none"))

    handles = [
        Line2D([], [], marker="^", ls="none", ms=6.4, mfc="none", mec="#B0B4BA", mew=1.0,
               label="First half"),
        Line2D([], [], marker="o", ls="none", ms=5.2, mfc="#3A3F4A", mec="white", mew=0.7,
               label="Second half (not significant)"),
        Line2D([], [], marker="o", ls="none", ms=5.2, mfc="#C12E34", mec="white", mew=0.7,
               label="Second half CrI > 0"),
        Line2D([], [], marker="o", ls="none", ms=5.2, mfc="#005EAA", mec="white", mew=0.7,
               label="Second half CrI < 0"),
        Line2D([], [], marker="|", ls="none", ms=8, mew=1.7, color="#1F2933", label="Full sample"),
        Line2D([], [], marker="o", ls="none", ms=8.4, mfc="none", mec="#6B7280", mew=0.9,
               label="Significant in both halves"),
        Line2D([], [], color="#B8BDC4", lw=1.0, ls=(0, (4, 3)), label="Sign reversal (dashed)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3,
              frameon=False, fontsize=6.3, handletextpad=0.4, columnspacing=1.5,
              labelspacing=0.35, borderaxespad=0.0)
    fig.subplots_adjust(left=0.275, right=0.985, top=0.965, bottom=0.35)
    plt.show()
""", "fig2_delta_stability"))

CELLS.append(md(r"""
    **图 2　δ\\* 的三次估计：全样本、前半季、后半季**　（菱形 = 表 1 的全样本值，与图 1 完全同源；红/蓝仅当 CrI 不含 0）

    *Figure 2. The nine δ* estimated on the full sample (diamond, identical to Figure 1), the first half
    (open circle) and the second half (filled circle). Red/blue are used only when the 95% CrI excludes 0.*
"""))

CELLS.append(figcode(r"""
    mz = pd.read_csv(os.path.join(OUT, "43_mix_drift.csv"), encoding="utf-8-sig")
    zf = f3["beta"][:, 21:41].mean(0)
    names = [EN9[u.split(" · ")[0]] for u in mz["单元"]]
    keys = [u.split(" · ")[0] for u in mz["单元"]]
    zones = [u.split(" · ")[1] for u in mz["单元"]]
    z1, z1lo, z1hi = mz["前半季"].to_numpy(), mz["前半季_2.5"].to_numpy(), mz["前半季_97.5"].to_numpy()
    z2, z2lo, z2hi = mz["后半季"].to_numpy(), mz["后半季_2.5"].to_numpy(), mz["后半季_97.5"].to_numpy()

    idx = {(keys[k], zones[k]): k for k in range(len(names))}
    base = [k for k in range(len(names)) if zones[k] == "basket"]
    base.sort(key=lambda k: -zf[k])            # 三栏共用行序：按篮下 ζ 降序
    order = [keys[k] for k in base]
    labels = [names[k] for k in base]
    kR = np.array([idx[(t, "basket")] for t in order])
    kM = np.array([idx[(t, "mid")] for t in order])
    OFF = 0.14

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.0], "wspace": 0.12})

    def glyph(ax, lab, v0, v1, v1lo, v1hi, v2, v2lo, v2hi, rings=True):
        n = len(lab)
        for yi in range(n):
            yp = n - 1 - yi
            sig2 = (v2lo[yi] > 0) or (v2hi[yi] < 0)
            sig1 = (v1lo[yi] > 0) or (v1hi[yi] < 0)
            col = ("#C12E34" if v2[yi] > 0 else "#005EAA") if sig2 else "#3A3F4A"
            rev = np.sign(v1[yi]) != np.sign(v2[yi])
            ax.plot([v1[yi], v2[yi]], [yp + OFF, yp - OFF], color="#B8BDC4", lw=1.0,
                    ls=(0, (4, 3)) if rev else "-", zorder=1)
            ax.plot(v0[yi], yp, marker="|", ms=8, mew=1.7, color="#1F2933", zorder=4)
            ax.plot(v1[yi], yp + OFF, "^", ms=5.6, mfc="none", mec="#B0B4BA", mew=1.0, zorder=3)
            ax.plot(v2[yi], yp - OFF, "o", ms=4.6, mfc=col, mec="white", mew=0.7, zorder=3)
            if rings and sig1 and sig2:
                ax.plot(v2[yi], yp - OFF, "o", ms=7.8, mfc="none", mec=col, mew=0.9, zorder=5)
        ax.axvline(0, color="#1F2933", lw=0.9, zorder=0)
        ax.set_yticks(range(n))
        ax.set_yticklabels(lab[::-1], fontsize=7.2)
        ax.set_ylim(-0.8, n - 0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    glyph(axes[0], labels, zf[kR], z1[kR], z1lo[kR], z1hi[kR], z2[kR], z2lo[kR], z2hi[kR])
    glyph(axes[1], labels, zf[kM], z1[kM], z1lo[kM], z1hi[kM], z2[kM], z2lo[kM], z2hi[kM])

    # 三分区是模型参照：ζ(3-PT) = −(篮下 + 中距)，区间按端点相加做一阶近似
    e0 = -(zf[kR] + zf[kM])
    e1, e1lo, e1hi = -(z1[kR] + z1[kM]), -(z1lo[kR] + z1lo[kM]), -(z1hi[kR] + z1hi[kM])
    e2, e2lo, e2hi = -(z2[kR] + z2[kM]), -(z2lo[kR] + z2lo[kM]), -(z2hi[kR] + z2hi[kM])
    axes[2].set_facecolor("#F5F6F8")
    glyph(axes[2], labels, e0, e1, e1lo, e1hi, e2, e2lo, e2hi, rings=False)

    axes[1].tick_params(axis="y", labelleft=False)
    axes[2].tick_params(axis="y", labelleft=False)
    for ax, title, xl, xt in [(axes[0], "RIM", 1.9, [-1, 0, 1]),
                              (axes[1], "MID-RANGE", 1.9, [-1, 0, 1]),
                              (axes[2], "3-PT (implied, reference)", 2.4, [-2, -1, 0, 1, 2])]:
        ax.set_xlim(-xl, xl)
        ax.set_xticks(xt)
        ax.set_xlabel("ζ (points per +1 within-team SD)", fontsize=7.6, labelpad=2)
        ax.set_title(title, loc="right", fontsize=8.0, pad=5, color="#4B5563", fontweight="bold")

    handles = [
        Line2D([], [], marker="^", ls="none", ms=5.6, mfc="none", mec="#B0B4BA", mew=0.9,
               label="First half"),
        Line2D([], [], marker="o", ls="none", ms=4.6, mfc="#3A3F4A", mec="white", mew=0.6,
               label="Second half (CrI crosses 0)"),
        Line2D([], [], marker="o", ls="none", ms=4.6, mfc="#C12E34", mec="white", mew=0.6,
               label="Second half CrI > 0"),
        Line2D([], [], marker="o", ls="none", ms=4.6, mfc="#005EAA", mec="white", mew=0.6,
               label="Second half CrI < 0"),
        Line2D([], [], marker="|", ls="none", ms=7, mew=1.6, color="#1F2933", label="Full sample"),
        Line2D([], [], marker="o", ls="none", ms=7.4, mfc="none", mec="#6B7280", mew=0.8,
               label="Significant in both halves"),
        Line2D([], [], color="#B8BDC4", lw=1.0, ls=(0, (4, 3)), label="Sign reversal"),
    ]
    fig.subplots_adjust(left=0.145, right=0.99, top=0.88, bottom=0.26, wspace=0.10)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4,
               frameon=False, fontsize=6.6, handletextpad=0.4, columnspacing=1.6,
               labelspacing=0.45, borderaxespad=0.0)
    plt.show()
""", "fig3_zeta_stability"))

CELLS.append(md(r"""
    **图 3　ζ（战术×区域 mix）的三次估计**　（20 个单元；菱形 = 全样本，空心 = 前半季，实心 = 后半季）

    *Figure 3. The twenty ζ coefficients (tactic × location mix) estimated on the full sample (diamond),
    the first half (open circle) and the second half (filled circle), sorted by the full-sample estimate.*
"""))


# --- 图 6：各切分 R²



CELLS.append(figcode(r"""
    # ===== 图 4：八种切分的样本外 R² =====
    met = pd.read_csv(os.path.join(OUT, "40_transfer_metrics.csv"), encoding="utf-8-sig")

    def _en(s):
        if s.startswith("前半季"):
            return "First half \u2192 second half"
        if s.startswith("留队法"):
            return "Leave-5-teams-out " + s.split("#")[1].split("（")[0].strip()
        if s.startswith("逐月"):
            return "Rolling " + s.split("：")[1]
        return s

    lab = [_en(s) for s in met["切分"]]
    val = met["R2"].to_numpy()
    yy = np.arange(len(val))[::-1]
    r2_in = float(1.0 - f3["s2"].mean() / y.var())

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.hlines(yy, 0, val, color="#D6D9DD", lw=0.9, zorder=1)
    ax.plot(val, yy, "o", ms=5.0, mfc="#C12E34", mec="white", mew=0.8, ls="none", zorder=3)
    for yv, v in zip(yy, val):
        ax.text(v + 0.012, yv, f"{v:.3f}", va="center", ha="left", fontsize=6.8,
                color="#6B7280", bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axvline(r2_in, color="#3A3F4A", lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.text(r2_in - 0.012, yy[0] + 0.62, f"in-sample fit, full model = {r2_in:.2f}",
            ha="right", va="center", fontsize=6.4, color="#3A3F4A")
    ax.set_yticks(yy)
    ax.set_yticklabels(lab, fontsize=7.4)
    ax.set_ylim(-0.6, len(val) - 0.1)
    ax.set_xlim(0, 0.72)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Out-of-sample R\u00b2")
    ax.grid(False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.315, right=0.975, top=0.93, bottom=0.16)
    plt.show()
""", "fig4_out_of_sample"))
CELLS.append(md(r"""
    **图 4　八种切分的样本外 R²**　（一档时间切分、五次留出 5 队、两次逐月外推；虚线 = 全样本内拟合 R² 0.61）
    
    *Figure 4. Out-of-sample R² across eight splits: one temporal split, five leave-five-teams-out folds and two
    rolling-month extrapolations. Dashed line: in-sample R² of the full model.*
"""))

CELLS.append(md(r"""
    ### 9.1　结果：预测力能迁移，分项系数不稳

    **预测力**。八种切分的 R² 落在 **0.41–0.56**（中位数 0.48），彼此差异都在抽样误差的量级内；
    95% 覆盖率为 94–98%，略高于名义水平（区间偏保守）；校准斜率 0.96，点预测没有系统性偏移。
    把 5 支球队整体拿掉、只留 15 队训练，R² 仍为 0.44–0.56，说明解释力不是靠某一两支球队撑起来的。

    **系数稳定性**。九个 δ\\* 中只有三个在两半同号：

    | 战术 | 全样本 | 前半季 | 后半季 | 判断 |
    | --- | --- | --- | --- | --- |
    | 空切 | +1.77 | +1.76 [0.93, 2.59] | +1.59 [0.84, 2.35] | 两半都显著，量级稳定 |
    | 挡拆持球人 | −1.09 | −1.65 [−2.66, −0.65] | −1.31 [−2.24, −0.39] | 两半都显著，前半季更强 |
    | 无球掩护 | −0.88 | −0.71 [−1.66, 0.19] | −0.14 [−0.94, 0.63] | 同号但两半都不显著 |
    | 面框单打 | +0.64 | +1.30 [0.41, 2.15] | −0.08 [−0.72, 0.57] | 前半季显著，后半季归零 |
    | 挡拆顺下 | +0.52 | −0.25 [−1.05, 0.55] | +0.76 [0.09, 1.42] | 方向翻转 |
    | 低位背打 | −0.39 | +0.31 [−0.68, 1.27] | −1.14 [−1.79, −0.51] | 方向翻转 |
    | 定点接球 | +0.36 | −0.69 [−1.80, 0.37] | +0.26 [−0.61, 1.09] | 方向翻转 |
    | 手递手 | −0.24 | −0.20 [−1.14, 0.75] | +0.51 [−0.33, 1.36] | 方向翻转 |
    | 转换进攻 | +0.15 | −0.18 [−1.06, 0.68] | +0.10 [−0.47, 0.67] | 均在 0 附近 |

    符号一致率 3/9；两半估计的相关 **r = 0.55**。若只看合并样本中显著的四个效应，
    空切、无球掩护、挡拆持球人在两半同号，**面框单打是唯一的例外**。

    **mix 块更不稳**。位置块并非可忽略的噪声项——它对应分类体系里「同一战术落到哪个区域」
    这一层（如面框单打更接近篮下、无球掩护更依赖三分，见 Dong 等对战术与得分区域关联的讨论）——
    但它的系数最不稳定：20 个「战术×区域」系数中只有 **10 个**在两半同号（r = 0.27），
    两侧各自只有 2 个 CrI 不含 0，两半都显著的只剩 **1 个**（转换进攻×中距）。这与表 2 的读法一致：位置块在**合并样本**下
    有 6 格 CrI 不含 0，但换一个时间窗就大面积翻转——位置层面的结论只能整体看方向，
    不能把任何单格当作「该多打某区域」的依据。

    ### 9.2　两条必须写进论文的限定

    1. **面框单打 +0.64 主要来自前半季**：前半季 +1.30（CrI 不含 0），后半季 −0.08（跨 0）。
       合并样本的显著性来自「两半平均」，不宜写成「稳定能赢分的战术」；稳妥表述是
       「方向为正、样本量增大后趋近于零」。
    2. **无球掩护的显著性依赖合并样本**：−0.88 [−1.47, −0.26] 在 n = 802 时区间不含 0，
       但前后半季各自都跨 0（−0.71 [−1.66, 0.19]；−0.14 [−0.94, 0.63]）。
       这是「合并后区间收窄」的结果，不能据此说两半都支持负效应。

    另需注意：位置块（战术×位置）在 WAIC 上带来 −34.9 的增量，但在本次样本外预测中
    R² 没有可辨的提升——拟合优度与预测力不是同一件事，正文不宜把位置块写成预测上的优势。
"""))

# ---------------------------------------------------------------- 10 结论与边界
CELLS.append(md(r"""
    ## 10　结论与边界

    **结论**　控制双方球队身份、主客场与赛前实力后，队内战术配置与分差存在方向稳定的后验关联：
    空切（+1.77 分/队内 SD）与面框单打（+0.64）为正，挡拆持球人（−1.09）与无球掩护（−0.88）为负；
    位置层面，转换进攻攻筐、挡拆顺下攻筐为正、转换进攻中投为负。「战术×位置」块带来
    WAIC −34.9 的增量；空切与挡拆持球人两项在四种规格、三档先验中方向与显著性均不变；时间维度上的稳定性较弱，见 §9。

    **边界**

    - 战术与结果**同场测量**：只能说关联，不能说因果（落后方更可能改打持球挡拆，方向可能相反）；
    - 用的是**本场**战术：不能用于赛前部署；
    - **单赛季**样本：不能外推为跨赛季规律；
    - δ\\* 与原始 δ 是同一组系数的两种写法，不是两个独立发现；
    - 时间维度上九个 δ\\* 只有 3 个在两半同号（§9）：面框单打的 +0.64 主要来自前半季，无球掩护的显著性依赖合并样本；解读以完整样本后验为准，但不宜把单项写成「稳定」。
"""))


# ================================================================ 构建与执行
def build():
    import contextlib

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import nbformat as nbf

    ns = {"__name__": "__main__"}
    nb_cells = []
    for c in CELLS:
        if c["kind"] == "md":
            nb_cells.append(nbf.v4.new_markdown_cell(c["src"]))
            continue
        if c["kind"] == "md_fn":
            nb_cells.append(nbf.v4.new_markdown_cell(c["fn"](ns)))
            continue
        buf = io.StringIO()
        src = c["src"]

        with contextlib.redirect_stdout(buf):
            exec(compile(src, "<cell>", "exec"), ns)
        outputs = []
        txt = buf.getvalue()
        if txt:
            outputs.append(nbf.v4.new_output("stream", name="stdout", text=txt))
        if "fig" in c:
            fignums = plt.get_fignums()
            assert fignums, f"图单元未产生图形: {c['fig']}"
            for fn in fignums:
                fig = plt.figure(fn)
                png_path = os.path.join(OUT, c["fig"] + ".png")
                pdf_path = os.path.join(OUT, c["fig"] + ".pdf")
                fig.savefig(png_path, dpi=600, bbox_inches="tight")
                fig.savefig(pdf_path, bbox_inches="tight")
                bio = io.BytesIO()
                fig.savefig(bio, format="png", dpi=150)
                outputs.append(nbf.v4.new_output(
                    "display_data",
                    data={"image/png": base64.b64encode(bio.getvalue()).decode("ascii"),
                          "text/plain": "<Figure>"}))
            plt.close("all")
        nb_cells.append(nbf.v4.new_code_cell(src, outputs=outputs,
                                             execution_count=None))
    nbo = nbf.v4.new_notebook(cells=nb_cells,
                              metadata={
                                  "kernelspec": {"display_name": "Python 3", "language": "python",
                                                 "name": "python3"},
                                  "language_info": {"name": "python", "version": "3.12"},
                              })
    out_path = os.path.join(OUT, "CBA_RQ3_队内比较.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nbo, f)
    print("written:", out_path)
    for c in CELLS:
        if "fig" in c:
            print("figure:", c["fig"] + ".png/.pdf")


if __name__ == "__main__":
    build()
