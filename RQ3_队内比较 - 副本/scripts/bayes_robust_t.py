#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RQ3 稳健版：Student-t 似然（尺度混合表示，保持共轭）。

观测 y_i ~ t_ν(mu_i, sigma)，等价于

    y_i | λ_i ~ N(mu_i, sigma^2 / λ_i),   λ_i ~ Gamma(ν/2, ν/2)

于是给定 λ 就是加权正态模型，β、v、σ² 仍是共轭更新，λ_i 再从 Gamma 条件分布抽。
自由度 ν 固定（默认 4），另跑 3 / 6 / 10 看尾部与系数是否敏感。

输出
----
32_bayes_t_coefficients.csv   t 似然下的 δ
33_ppc_t.csv                  t 似然的 PPC（与正态版对照）
33_ppc_t_meta.json            ν 敏感性
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import bayes_rq3 as B
import bayes_zones as Z

OUT = B.OUT
TAC = B.TAC
SEEDS = [11, 12, 13, 14]
SD = [20, 10, 5] + [2.5] * 18 + [2.5] * 29
ZONE_IDX = list(range(21, 50))


def build(d: dict) -> np.ndarray:
    n = len(d["y"])
    base = np.column_stack([np.ones(n), d["home"], d["S"]])
    return np.column_stack([base, d["D_w"], d["D_b"], Z.zone_matrices(d)])


def gibbs_t(X, y, Zmat, beta_sd, blocks, nu=4.0, seeds=SEEDS, iters=4000,
            burn=1000, thin=2, ig=(0.01, 0.01), tau_prior=(0.5, 0.5)):
    a0, b0 = ig
    ta, tb = tau_prior
    n, p = X.shape
    k = Zmat.shape[1]
    base_prec = 1.0 / np.asarray(beta_sd, float) ** 2
    idx = {name: np.asarray(ix, int) for name, ix in (blocks or {}).items()}
    tau2 = {name: 1.0 for name in idx}
    out_b, out_w, out_s2, out_sw2 = [], [], [], []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        w = np.zeros(k)
        r = y - X @ beta - Zmat @ w
        s2 = max(float(r @ r) / (n - p - k), 1.0)
        sw2 = max(float(w @ w) / max(k, 1), 1.0)
        lam = np.ones(n)

        for it in range(iters):
            # --- λ | rest（尺度混合）---
            shape = (nu + 1.0) / 2.0
            rate = (nu + r ** 2 / s2) / 2.0
            lam = rng.gamma(shape, 1.0 / rate)

            # --- β | rest（加权岭）---
            prec0 = base_prec.copy()
            for name, ix in idx.items():
                prec0[ix] = 1.0 / tau2[name]
            XtLX = X.T @ (X * lam[:, None])
            V = np.linalg.inv(XtLX / s2 + np.diag(prec0))
            m = V @ (X.T @ (lam * (y - Zmat @ w))) / s2
            V = (V + V.T) * 0.5
            beta = rng.multivariate_normal(m, V, check_valid="ignore")

            # --- v | rest（加权逐队更新）---
            r = y - X @ beta - Zmat @ w
            nw = (Zmat * Zmat).T @ lam
            for j in range(k):
                zj = Zmat[:, j]
                num = float(zj @ (lam * r)) + w[j] * float(nw[j])
                prec = 1.0 / sw2 + float(nw[j]) / s2
                new = num / s2 / prec
                r -= zj * (new - w[j])
                w[j] = new

            # --- 方差成分 | rest ---
            ssr = float(np.sum(lam * r ** 2))
            s2 = (b0 + ssr / 2.0) / rng.gamma(a0 + n / 2.0, 1.0)
            sw2 = (b0 + float(w @ w) / 2.0) / rng.gamma(a0 + k / 2.0, 1.0)
            for name, ix in idx.items():
                tau2[name] = (tb + float(beta[ix] @ beta[ix]) / 2.0) / \
                             rng.gamma(ta + len(ix) / 2.0, 1.0)

            if it >= burn and (it - burn) % thin == 0:
                out_b.append(beta.copy())
                out_w.append(w.copy())
                out_s2.append(s2)
                out_sw2.append(sw2)

    return {"beta": np.asarray(out_b).reshape(-1, p),
            "w": np.asarray(out_w).reshape(-1, k),
            "s2": np.ravel(np.asarray(out_s2)),
            "sw2": np.ravel(np.asarray(out_sw2))}


def ppc(mu, s2, y, nu=None, nsim=2000, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(mu), size=nsim, replace=False)
    def st(v):
        return {"均值": float(v.mean()), "SD": float(v.std()),
                "P5": float(np.percentile(v, 5)), "P95": float(np.percentile(v, 95)),
                "|分差|>20": float((np.abs(v) > 20).mean())}
    obs = st(y)
    sim = {k: [] for k in obs}
    for s in idx:
        sd = np.sqrt(s2[s])
        draw = mu[s] + sd * (rng.standard_t(nu, len(y)) if nu else rng.normal(size=len(y)))
        for k, v in st(draw).items():
            sim[k].append(v)
    rows = []
    for k, v in obs.items():
        arr = np.asarray(sim[k])
        rows.append({"统计量": k, "观测": v, "预测均值": arr.mean(),
                     "预测2.5%": np.percentile(arr, 2.5),
                     "预测97.5%": np.percentile(arr, 97.5),
                     "p_Bayes": float(np.mean(arr >= v))})
    return pd.DataFrame(rows)


def pit_values(mu, s2, y, nu=None):
    z = (y[None, :] - mu) / np.sqrt(s2)[:, None]
    cdf = stats.t.cdf(z, df=nu) if nu else stats.norm.cdf(z)
    return cdf.mean(axis=0)


def main() -> None:
    d = B.load()
    y, Zmat = d["y"], d["Z"]
    X = build(d)

    print("[t] ν=4 拟合…")
    f = gibbs_t(X, y, Zmat, SD, {"zone_w": ZONE_IDX}, nu=4.0)
    c = B.contrast_draws(f["beta"])
    rows = []
    for j, t in enumerate(TAC):
        v = c[:, j]
        rows.append({"战术": t, "对比_每SD": float(v.mean()),
                     "2.5%": float(np.percentile(v, 2.5)),
                     "97.5%": float(np.percentile(v, 97.5)),
                     "P(>0)": float((v > 0).mean())})
    CO = pd.DataFrame(rows)
    CO.to_csv(os.path.join(OUT, "32_bayes_t_coefficients.csv"), index=False, encoding="utf-8-sig")
    print(CO.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    mu = np.empty((len(f["beta"]), len(y)))
    for a in range(0, len(f["beta"]), 400):
        b = slice(a, min(a + 400, len(f["beta"])))
        mu[b] = (X @ f["beta"][b].T + Zmat @ f["w"][b].T).T

    P = ppc(mu, f["s2"], y, nu=4.0)
    P.to_csv(os.path.join(OUT, "33_ppc_t.csv"), index=False, encoding="utf-8-sig")
    print("\n[t PPC]")
    print(P.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    pit = pit_values(mu, f["s2"], y, nu=4.0)
    print(f"[t PIT] 中间 80% = {np.mean((pit > 0.1) & (pit < 0.9)):.3f}")

    # ν 敏感性（只用 Cut / PnR 两个系数）
    sens = []
    for nu in (3.0, 6.0, 10.0):
        print(f"[t] ν={nu:g} 拟合（2 链）…")
        g = gibbs_t(X, y, Zmat, SD, {"zone_w": ZONE_IDX}, nu=nu, seeds=SEEDS[:2], iters=2500)
        cg = B.contrast_draws(g["beta"])
        sens.append({"nu": nu, "空切": float(cg[:, 7].mean()),
                     "挡拆持球人": float(cg[:, 1].mean()),
                     "R2": float(np.var(X @ g["beta"].mean(0) + Zmat @ g["w"].mean(0)) /
                                (np.var(X @ g["beta"].mean(0) + Zmat @ g["w"].mean(0)) + g["s2"].mean()))})
    S = pd.DataFrame(sens)
    print(S.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    with open(os.path.join(OUT, "33_ppc_t_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"nu_sensitivity": sens, "seeds": SEEDS}, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
