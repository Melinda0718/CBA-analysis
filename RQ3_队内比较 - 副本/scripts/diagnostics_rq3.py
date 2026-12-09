#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RQ3 诊断：后验预测检验（PPC）+ 前后半季稳定性 + ESS。

三件事：
1. PPC：用后验模拟的分差分布和实际比，看模型像不像数据（PIT 是否均匀、均值/SD/尾部）；
2. 半季稳定性：按日期把 401 场切成前后两半，各自拟合，比 9 个 δ 的方向与幅度；
3. ESS：关键参数的有效样本量（按链计算自相关）。

输出
----
29_ppc_summary.csv    观测 vs 后验预测的统计量
29_ppc_pit.csv        PIT 十分位计数（均匀 = 校准）
30_half_stability.csv 前后半季 δ 对照
31_oos.csv            前半季拟合、后半季预测的 R²/RMSE/覆盖率
ppc_pit.png           PIT 直方图
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import bayes_rq3 as B
import bayes_zones as Z

OUT = B.OUT
TAC = B.TAC
SEEDS = [11, 12, 13, 14]
SD = [20, 10, 5] + [2.5] * 18 + [2.5] * 29
ZONE_IDX = list(range(21, 50))


def build(d: dict) -> tuple[np.ndarray, np.ndarray]:
    n = len(d["y"])
    base = np.column_stack([np.ones(n), d["home"], d["S"]])
    Wz = Z.zone_matrices(d)
    X = np.column_stack([base, d["D_w"], d["D_b"], Wz])
    return X, Wz


def fit(X, y, Zmat, iters=4000):
    return Z.gibbs_zone(X, y, Zmat, SD, blocks={"zone_w": ZONE_IDX},
                        seeds=SEEDS, iters=iters)


def mu_draws(X, Zmat, f, chunk=400):
    beta, w = f["beta"], f["w"]
    out = np.empty((len(beta), len(X)))
    for a in range(0, len(beta), chunk):
        b = slice(a, min(a + chunk, len(beta)))
        out[b] = (X @ beta[b].T + Zmat @ w[b].T).T
    return out


def ess_1d(x: np.ndarray) -> float:
    """Geyer initial-positive-sequence ESS。"""
    n = len(x)
    x = x - x.mean()
    v = float(x @ x) / n
    if v <= 0:
        return float(n)
    rho = np.correlate(x, x, mode="full")[n - 1:] / (n * v)
    s = 0.0
    for k in range(1, n // 2):
        pair = rho[2 * k - 1] + rho[2 * k]
        if pair <= 0:
            break
        s += pair
    return float(n / (1 + 2 * s))


def main() -> None:
    d = B.load()
    y, Zmat = d["y"], d["Z"]
    X, _ = build(d)
    df = d["df"]

    print("[full] 拟合主模型（占比 + 位置）…")
    f = fit(X, y, Zmat)
    mu = mu_draws(X, Zmat, f)
    s2 = f["s2"]

    # ---------- PPC ----------
    def pp_stat(sample):
        return {"均值": float(np.mean(sample)), "SD": float(np.std(sample)),
                "P5": float(np.percentile(sample, 5)), "P95": float(np.percentile(sample, 95)),
                "|分差|>20 占比": float(np.mean(np.abs(sample) > 20))}

    obs = pp_stat(y)
    sim = {k: [] for k in obs}
    rng = np.random.default_rng(7)
    for s in rng.choice(len(mu), size=2000, replace=False):
        drawn = rng.normal(mu[s], np.sqrt(s2[s]))
        st = pp_stat(drawn)
        for k in sim:
            sim[k].append(st[k])
    rows = []
    for k, v in obs.items():
        arr = np.asarray(sim[k])
        rows.append({"统计量": k, "观测": v, "预测均值": float(arr.mean()),
                     "预测2.5%": float(np.percentile(arr, 2.5)),
                     "预测97.5%": float(np.percentile(arr, 97.5)),
                     "p_Bayes": float(np.mean(arr >= v))})
    PPC = pd.DataFrame(rows)
    PPC.to_csv(os.path.join(OUT, "29_ppc_summary.csv"), index=False, encoding="utf-8-sig")
    print(PPC.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    # PIT
    from scipy.stats import norm
    pit = norm.cdf((y[None, :] - mu) / np.sqrt(s2)[:, None]).mean(axis=0)
    dec = np.clip((pit * 10).astype(int), 0, 9)
    PIT = pd.DataFrame({"十分位": range(10),
                        "计数": [int((dec == k).sum()) for k in range(10)]})
    PIT["期望"] = len(pit) / 10
    PIT.to_csv(os.path.join(OUT, "29_ppc_pit.csv"), index=False, encoding="utf-8-sig")
    print(f"[PIT] 落在中间 80% 的比例 = {np.mean((pit > 0.1) & (pit < 0.9)):.3f}（均匀时 0.80）")

    # ---------- ESS ----------
    draws_per_chain = len(f["beta"]) // len(SEEDS)
    ess_rows = []
    for name, ix in [("δ_空切", 3 + 7), ("δ_挡拆持球人", 3 + 1), ("σ²", None), ("σ_w²", None)]:
        if ix is None:
            seq = f["s2"] if name == "σ²" else f["sw2"]
            mat = seq.reshape(len(SEEDS), draws_per_chain)
        else:
            mat = f["beta"][:, ix].reshape(len(SEEDS), draws_per_chain)
        ess = sum(ess_1d(mat[c]) for c in range(len(SEEDS)))
        ess_rows.append({"参数": name, "ESS": ess, "保留样本": len(f["beta"])})
    ESS = pd.DataFrame(ess_rows)
    print(ESS.to_string(index=False, float_format=lambda v: f"{v:.0f}"))

    # ---------- 半季稳定性 ----------
    dates = pd.to_datetime(df["date"])
    cut = dates.median()
    h1 = (dates <= cut).to_numpy()
    h2 = ~h1
    print(f"[split] 前半 {h1.sum()} 行 / 后半 {h2.sum()} 行 | 切点 {cut.date()}")

    print("[h1] 拟合…"); f1 = fit(X[h1], y[h1], Zmat[h1], iters=3000)
    print("[h2] 拟合…"); f2 = fit(X[h2], y[h2], Zmat[h2], iters=3000)

    c1 = B.contrast_draws(f1["beta"])
    c2 = B.contrast_draws(f2["beta"])
    rows = []
    for j, t in enumerate(TAC):
        a, b = c1[:, j], c2[:, j]
        rows.append({"战术": t, "前half": float(a.mean()),
                     "前2.5%": float(np.percentile(a, 2.5)), "前97.5%": float(np.percentile(a, 97.5)),
                     "后half": float(b.mean()),
                     "后2.5%": float(np.percentile(b, 2.5)), "后97.5%": float(np.percentile(b, 97.5)),
                     "差": float(b.mean() - a.mean()),
                     "方向一致": bool(np.sign(a.mean()) == np.sign(b.mean()))})
    HS = pd.DataFrame(rows)
    HS.to_csv(os.path.join(OUT, "30_half_stability.csv"), index=False, encoding="utf-8-sig")
    print(HS[["战术", "前half", "后half", "差", "方向一致"]]
          .to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    print(f"[half] 方向一致 {int(HS['方向一致'].sum())}/10 | 相关系数 {np.corrcoef(HS['前half'], HS['后half'])[0,1]:.3f}")

    # ---------- 前半拟合、后半预测 ----------
    bm = f1["beta"].mean(0)
    wm = f1["w"].mean(0)
    mu_oos = X[h2] @ bm + Zmat[h2] @ wm
    s_oos = float(np.sqrt(f1["s2"].mean()))
    r2 = 1 - np.sum((y[h2] - mu_oos) ** 2) / np.sum((y[h2] - y[h2].mean()) ** 2)
    rmse = float(np.sqrt(np.mean((y[h2] - mu_oos) ** 2)))
    cover = float(np.mean(np.abs(y[h2] - mu_oos) <= 1.96 * s_oos))
    OOS = pd.DataFrame([{"拟合": "前半季", "预测": "后半季", "n": int(h2.sum()),
                         "R2": float(r2), "RMSE": rmse, "95%覆盖率": cover}])
    OOS.to_csv(os.path.join(OUT, "31_oos.csv"), index=False, encoding="utf-8-sig")
    print(OOS.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
        ax.bar(PIT["十分位"], PIT["计数"], color="#3f7fbf", width=0.8)
        ax.axhline(PIT["期望"].iloc[0], color="#b23b3b", ls="--", lw=1)
        ax.set_xlabel("PIT 十分位（均匀 = 校准）")
        ax.set_ylabel("观测数")
        ax.set_title("RQ3 后验预测检验：PIT 分布", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "ppc_pit.png"))
        plt.close(fig)
        print("[plot] ppc_pit.png")
    except Exception as exc:
        print(f"[plot] 跳过：{exc}")


if __name__ == "__main__":
    main()
