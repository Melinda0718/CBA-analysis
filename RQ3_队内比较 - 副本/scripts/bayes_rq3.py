#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RQ3 · 贝叶斯分层线性回归（brms 等价实现）+ 成分数据（CLR）稳健性检验

模型（与 brms 公式的对应关系）
------------------------------
brms 写法（Mundlak / 相关随机效应）：

    margin ~ home + S_own + within(d1..d9) + between(d1..d9) + (1 | team) + (1 | opp)

其中 d_j = (own_s_j - opp_s_j) / 队内 SD，Putbacks 作参照；
within = d - 队均值，between = 队均值。加入 between 是为了让 δ 只由
**队内场间变化**识别——否则随机截距收缩时，队间差异会漏进 δ。
因为数据是「一场两行、主客镜像」，两个随机截距必然共线（θ_o = -α_o），
所以实际拟合用**一份球队效应、按 +1 / -1 进入**：

    margin_i = a + b*home_i + g*S_i + Σ_j δ_j*within_ij + Σ_j γ_j*between_ij
               + w_{team(i)} - w_{opp(i)} + e_i
    w_t ~ N(0, sigma_w^2),  e_i ~ N(0, sigma^2)

这与 `(1|team)+(1|opp)` 在镜像数据上的可识别部分是等价的，但不会出现
两个随机截距互相抵消的采样问题。

推断用共轭 Gibbs（正态-逆伽马），4 条链；不做 p 值，报告后验均值、
95% 可信区间与 P(δ>0)。

输出
----
20_bayes_coefficients.csv   9 个战术的后验（原始 δ 与 1/9 组成对比）
21_bayes_variance.csv       方差成分与收敛诊断
22_bayes_fit.csv            m1 / m4 / CLR 的后验 R² 与残差 SD
23_bayes_shrinkage.csv      20 支球队的收缩前后对照
24_bayes_prior_sensitivity.csv  先验尺度敏感性
25_bayes_manifest.json      运行清单
bayes_forest.png            后验森林图
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
OUT = os.environ.get("CBA_RQ3_OUT", os.path.join(BASE, "RQ3_队内比较"))
MAT = os.path.join(OUT, "00_team_game_matrix.csv")

TAC = ["Transitions", "Pick & Roll Ball Handler", "Isolation", "Post up", "Spot up",
       "Off screen", "Handoff", "Cut", "Pick & Roll Roll Man", "Putbacks"]
OWN_S = [f"own_s{i+1}" for i in range(10)]
OPP_S = [f"opp_s{i+1}" for i in range(10)]

CHAINS = 4
ITERS = 4000
BURN = 1000
THIN = 2
SEEDS = [11, 12, 13, 14]
IG_A, IG_B = 0.01, 0.01          # 方差成分的弱信息先验（逆伽马）
DELTA_SD = 2.5                   # 标准化尺度上的 δ 先验 SD（brms 默认 t3(0,2.5) 的正态近似）


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def clr(mat: np.ndarray) -> np.ndarray:
    m = np.where(mat <= 0, 5e-4, mat)
    m = m / m.sum(axis=1, keepdims=True)
    lg = np.log(m)
    return lg - lg.mean(axis=1, keepdims=True)


def load() -> dict:
    df = pd.read_csv(MAT)
    assert len(df) == 802, f"行数异常：{len(df)}"
    assert np.allclose(df[OWN_S].sum(axis=1), 100), "占比未闭合"

    # 队内 SD（与 OLS 口径一致：按 team 去均值）
    sd_w = {c: float(np.sqrt(np.mean((df[c] - df.groupby("team")[c].transform("mean")) ** 2)))
            for c in OWN_S}

    diff = np.column_stack([(df[OWN_S[i]] - df[OPP_S[i]]) / sd_w[OWN_S[i]] for i in range(10)])
    D = diff[:, :9]                                   # 丢 Putbacks 作参照
    S = (df["S_own"] - df["S_own"].mean()) / df["S_own"].std(ddof=0)

    C = clr(df[OWN_S].to_numpy(float)) - clr(df[OPP_S].to_numpy(float))
    C = C[:, :9]                                      # clr 坐标丢一维，避免与截距共线
    C = (C - C.mean(0)) / C.std(0)

    team_c = pd.Categorical(df["team"])
    opp_c = pd.Categorical(df["opp"])
    teams = list(team_c.categories)
    k = len(teams)
    Z = np.zeros((len(df), k))
    rows = np.arange(len(df))
    Z[rows, team_c.codes] += 1.0
    Z[rows, opp_c.codes] -= 1.0

    # Mundlak 分解：队内（within）与队间（between）
    def split(Dmat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tab = pd.DataFrame(Dmat)
        tab["_t"] = team_c.codes
        mean_t = tab.groupby("_t").transform("mean").to_numpy(float)
        return Dmat - mean_t, mean_t

    D_w, D_b = split(D)
    C_w, C_b = split(C)

    return dict(df=df, D=D, D_w=D_w, D_b=D_b, C=C, C_w=C_w, C_b=C_b,
                S=S.to_numpy(float), Z=Z, teams=teams,
                y=df["margin"].to_numpy(float), home=df["home"].to_numpy(float),
                sd_w=sd_w, team_codes=team_c.codes, opp_codes=opp_c.codes)


def design(mode: str, d: dict) -> tuple[np.ndarray, list[str]]:
    cols = [np.ones(len(d["y"])), d["home"], d["S"]]
    names = ["Intercept", "home", "S_own"]
    if mode == "m4":
        cols += [d["D_w"][:, j] for j in range(9)]
        cols += [d["D_b"][:, j] for j in range(9)]
        names += [f"within_{t}" for t in TAC[:9]] + [f"between_{t}" for t in TAC[:9]]
    elif mode == "clr":
        cols += [d["C_w"][:, j] for j in range(9)]
        cols += [d["C_b"][:, j] for j in range(9)]
        names += [f"clr_w{j+1}" for j in range(9)] + [f"clr_b{j+1}" for j in range(9)]
    return np.column_stack(cols), names


# --------------------------------------------------------------------------- #
# Gibbs
# --------------------------------------------------------------------------- #
def gibbs(X, y, Z, seeds, beta_sd, iters=ITERS, burn=BURN, thin=THIN,
          ig=(IG_A, IG_B)) -> dict:
    a0, b0 = ig
    n, p = X.shape
    k = Z.shape[1]
    XtX = X.T @ X
    prec0 = np.diag(1.0 / np.asarray(beta_sd, float) ** 2)
    out = {key: [] for key in ("beta", "w", "s2", "sw2", "r2", "loglik")}
    rhat_src = {key: [] for key in ("beta", "w", "s2", "sw2")}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        w = np.zeros(k)
        base = y - X @ beta - Z @ w
        s2 = max(float(base @ base) / (n - p - k), 1.0)
        sw2 = max(float(w @ w) / max(k, 1), 1.0)
        b_draw, w_draw, s_draw, sw_draw = [], [], [], []

        for it in range(iters):
            # --- beta | rest ---
            V = np.linalg.inv(XtX / s2 + prec0)
            m = V @ (X.T @ (y - Z @ w)) / s2
            V = (V + V.T) * 0.5
            beta = rng.multivariate_normal(m, V, check_valid="ignore")

            # --- w | rest（逐队更新，O(n)） ---
            base = y - X @ beta - Z @ w
            n_j = (Z * Z).sum(0)
            for j in range(k):
                zj = Z[:, j]
                num = float(zj @ base) + w[j] * float(n_j[j])
                prec = 1.0 / sw2 + float(n_j[j]) / s2
                new = num / s2 / prec
                base -= zj * (new - w[j])
                w[j] = new

            # --- 方差成分 | rest ---
            ssr = float(base @ base)
            s2 = (b0 + ssr / 2.0) / rng.gamma(a0 + n / 2.0, 1.0)
            sw2 = (b0 + float(w @ w) / 2.0) / rng.gamma(a0 + k / 2.0, 1.0)

            if it >= burn and (it - burn) % thin == 0:
                fit = X @ beta + Z @ w
                r2 = float(np.var(fit) / (np.var(fit) + s2))
                b_draw.append(beta.copy())
                w_draw.append(w.copy())
                s_draw.append(s2)
                sw_draw.append(sw2)
                out["r2"].append(r2)
                out["loglik"].append(0.0)

        out["beta"].append(np.asarray(b_draw))
        out["w"].append(np.asarray(w_draw))
        out["s2"].append(np.asarray(s_draw))
        out["sw2"].append(np.asarray(sw_draw))
        rhat_src["beta"].append(np.asarray(b_draw))
        rhat_src["w"].append(np.asarray(w_draw))
        rhat_src["s2"].append(np.asarray(s_draw))
        rhat_src["sw2"].append(np.asarray(sw_draw))

    stack = {k: np.concatenate(v, axis=0) for k, v in out.items()
             if k not in ("loglik", "r2")}
    stack["r2"] = np.asarray(out["r2"])
    return dict(draws=stack, chains=rhat_src)


def split_rhat(chains: list[np.ndarray]) -> float:
    """对每个标量参数按链切半，返回最大 split-Rhat（数组参数取逐列最大）。"""
    arr = [np.asarray(c, float) for c in chains]
    m = len(arr)
    half = [np.vstack([a[: len(a) // 2], a[len(a) // 2: 2 * (len(a) // 2)]]) for a in arr]
    # half: (2, n/2, p)
    seqs = np.stack([h for a in half for h in a], axis=0)  # (2m, n/2, p)
    n = seqs.shape[1]
    means = seqs.mean(axis=1)
    vars_ = seqs.var(axis=1, ddof=1)
    W = vars_.mean(axis=0)
    B = n * means.var(axis=0, ddof=1)
    var_hat = (n - 1) / n * W + B / n
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(var_hat / W)
    r = r[np.isfinite(r)]
    return float(np.max(r)) if r.size else float("nan")


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def contrast_draws(beta_draw: np.ndarray) -> np.ndarray:
    """1/9 组成对比：c_j = δ_j - mean(其余 9 项，Putbacks 记 0)。"""
    d = np.zeros((beta_draw.shape[0], 10))
    d[:, :9] = beta_draw[:, 3:12]
    out = np.empty_like(d)
    for j in range(10):
        others = [k for k in range(10) if k != j]
        out[:, j] = d[:, j] - d[:, others].mean(axis=1)
    return out


def summarise(name: str, x: np.ndarray) -> dict:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {"后验均值": float(x.mean()), "SD": float(x.std(ddof=1)),
            "2.5%": float(lo), "97.5%": float(hi),
            "P(>0)": float((x > 0).mean()), "P(<0)": float((x < 0).mean())}


def main() -> None:
    t0 = time.time()
    d = load()
    df = d["df"]
    print(f"[data] {len(df)} 行 | {len(d['teams'])} 队 | 分差 SD = {d['y'].std(ddof=1):.2f}")

    X1, n1 = design("m1", d)
    X4, n4 = design("m4", d)
    XC, nC = design("clr", d)

    sd1 = [20, 10, 5]
    sd4 = sd1 + [DELTA_SD] * 18
    sdC = sd1 + [DELTA_SD] * 18

    print("[m1] 拟合：底子 + 主客 + 赛前实力 …")
    fit1 = gibbs(X1, d["y"], d["Z"], SEEDS, sd1)
    print("[m4] 拟合：m1 + 9 项主客战术差 …")
    fit4 = gibbs(X4, d["y"], d["Z"], SEEDS, sd4)
    print("[clr] 拟合：CLR 坐标版 …")
    fitc = gibbs(XC, d["y"], d["Z"], SEEDS, sdC)

    # ---------------- 系数 ----------------
    b4 = fit4["draws"]["beta"]
    con = contrast_draws(b4)
    rows = []
    for j, tac in enumerate(TAC):
        raw = b4[:, 3 + j] if j < 9 else np.zeros(len(b4))
        cj = con[:, j]
        sm = summarise(tac, raw)
        sm = {k: (np.nan if j == 9 and k.startswith("P(") else v) for k, v in sm.items()}
        rows.append({
            "战术": tac,
            "后验均值_每SD": float(raw.mean()),
            **{k: v for k, v in sm.items() if k != "后验均值"},
            "对比_每SD": float(cj.mean()),
            "对比_2.5%": float(np.percentile(cj, 2.5)),
            "对比_97.5%": float(np.percentile(cj, 97.5)),
            "P(对比>0)": float((cj > 0).mean()),
            "对比_每pp": float(cj.mean() / d["sd_w"][OWN_S[j]]),
        })
    COEF = pd.DataFrame(rows)
    COEF.to_csv(os.path.join(OUT, "20_bayes_coefficients.csv"), index=False, encoding="utf-8-sig")
    print("\n[系数]")
    print(COEF[["战术", "对比_每SD", "对比_2.5%", "对比_97.5%", "P(对比>0)"]]
          .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    # ---------------- 方差成分 ----------------
    var_rows = []
    for label, arr in [("sigma（残差 SD）", np.sqrt(fit4["draws"]["s2"])),
                       ("sigma_w（球队效应 SD）", np.sqrt(fit4["draws"]["sw2"]))]:
        s = summarise(label, arr)
        var_rows.append({"参数": label, **s})
    var_rows.append({"参数": "Rhat_max（beta）",
                     "后验均值": split_rhat(fit4["chains"]["beta"]), "SD": np.nan,
                     "2.5%": np.nan, "97.5%": np.nan, "P(>0)": np.nan, "P(<0)": np.nan})
    var_rows.append({"参数": "Rhat_max（w）",
                     "后验均值": split_rhat(fit4["chains"]["w"]), "SD": np.nan,
                     "2.5%": np.nan, "97.5%": np.nan, "P(>0)": np.nan, "P(<0)": np.nan})
    var_rows.append({"参数": "Rhat_max（sigma）",
                     "后验均值": split_rhat(fit4["chains"]["s2"]), "SD": np.nan,
                     "2.5%": np.nan, "97.5%": np.nan, "P(>0)": np.nan, "P(<0)": np.nan})
    VAR = pd.DataFrame(var_rows)
    VAR.to_csv(os.path.join(OUT, "21_bayes_variance.csv"), index=False, encoding="utf-8-sig")
    print("\n[方差成分]")
    print(VAR.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---------------- 拟合度 ----------------
    def r2_row(label, fit):
        r = fit["draws"]["r2"]
        return {"模型": label, "R2_均值": float(r.mean()),
                "R2_2.5%": float(np.percentile(r, 2.5)),
                "R2_97.5%": float(np.percentile(r, 97.5)),
                "残差SD_均值": float(np.sqrt(fit["draws"]["s2"]).mean()),
                "n": len(d["y"])}

    FIT = pd.DataFrame([r2_row("m1 底子+主客+赛前实力", fit1),
                        r2_row("m4 m1+主客战术差（9 项）", fit4),
                        r2_row("m4-clr CLR 坐标版", fitc)])
    FIT["ΔR2_相对m1"] = FIT["R2_均值"] - FIT.loc[0, "R2_均值"]
    FIT.to_csv(os.path.join(OUT, "22_bayes_fit.csv"), index=False, encoding="utf-8-sig")
    print("\n[拟合度]")
    print(FIT.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---------------- 收缩 ----------------
    w = fit4["draws"]["w"]
    beta_mean = b4.mean(0)
    resid = d["y"] - X4 @ beta_mean
    rows = []
    for t, name in enumerate(d["teams"]):
        own = d["team_codes"] == t
        n_t = int(own.sum())
        raw = float(resid[own].mean())
        rows.append({"球队": name, "场次": n_t, "未收缩队均残差": raw,
                     "收缩后_w": float(w[:, t].mean()), "w_SD": float(w[:, t].std(ddof=1)),
                     "收缩比": float(w[:, t].mean() / raw) if abs(raw) > 1e-9 else np.nan})
    SHR = pd.DataFrame(rows).sort_values("收缩后_w", ascending=False)
    SHR.to_csv(os.path.join(OUT, "23_bayes_shrinkage.csv"), index=False, encoding="utf-8-sig")
    print("\n[收缩] 未收缩 SD = "
          f"{SHR['未收缩队均残差'].std(ddof=1):.2f} | 收缩后 SD = {SHR['收缩后_w'].std(ddof=1):.2f}")

    # ---------------- 先验敏感性 ----------------
    sens = []
    for scale in (1.0, 2.5, 5.0):
        f = fit4 if scale == DELTA_SD else gibbs(X4, d["y"], d["Z"], SEEDS[:2], sd1 + [scale] * 18)
        bb = f["draws"]["beta"]
        cc = contrast_draws(bb)
        sens.append({"δ先验SD": scale,
                     "Cut_对比均值": float(cc[:, 7].mean()),
                     "Cut_P(>0)": float((cc[:, 7] > 0).mean()),
                     "PnR球权_对比均值": float(cc[:, 1].mean()),
                     "PnR球权_P(>0)": float((cc[:, 1] > 0).mean()),
                     "R2_均值": float(f["draws"]["r2"].mean())})
    SENS = pd.DataFrame(sens)
    SENS.to_csv(os.path.join(OUT, "24_bayes_prior_sensitivity.csv"), index=False, encoding="utf-8-sig")
    print("\n[先验敏感性]")
    print(SENS.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---------------- 森林图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        order = COEF.sort_values("对比_每SD")
        ypos = np.arange(len(order))
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
        ax.errorbar(order["对比_每SD"], ypos,
                    xerr=[order["对比_每SD"] - order["对比_2.5%"],
                          order["对比_97.5%"] - order["对比_每SD"]],
                    fmt="o", color="#2f6f9f", ecolor="#9bb7cc", capsize=3, ms=5)
        ax.axvline(0, color="#b23b3b", lw=1, ls="--")
        ax.set_yticks(ypos)
        ax.set_yticklabels(order["战术"], fontsize=9)
        ax.set_xlabel("后验对比（分 / 队内 SD，95% 可信区间）")
        ax.set_title("RQ3 贝叶斯分层：9 类战术的主客差关联", fontsize=11)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "bayes_forest.png"))
        plt.close(fig)
        print("[plot] bayes_forest.png 已写出")
    except Exception as exc:  # 画图不是主产物
        print(f"[plot] 跳过：{exc}")

    # ---------------- 清单 ----------------
    manifest = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.abspath(__file__),
        "data": {"file": MAT, "rows": int(len(df)), "teams": len(d["teams"]),
                 "sha1": __import__("hashlib").sha1(open(MAT, "rb").read()).hexdigest()},
        "model": {"formula": "margin ~ home + S_own + within(d1..d9) + between(d1..d9)"
                             " + (1|team) - (1|opp)",
                  "parameterisation": "single team effect, +1 own / -1 opp (mirror-consistent); "
                                      "Mundlak within/between split",
                  "delta_prior_sd": DELTA_SD, "ig_prior": [IG_A, IG_B]},
        "mcmc": {"chains": CHAINS, "iters": ITERS, "burn": BURN, "thin": THIN, "seeds": SEEDS},
        "convergence": {"rhat_beta": split_rhat(fit4["chains"]["beta"]),
                        "rhat_w": split_rhat(fit4["chains"]["w"]),
                        "rhat_sigma": split_rhat(fit4["chains"]["s2"])},
        "fit": FIT.set_index("模型").round(4).to_dict(orient="index"),
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "25_bayes_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"\n[done] {time.time() - t0:.1f} s | 输出目录 {OUT}")


if __name__ == "__main__":
    main()
