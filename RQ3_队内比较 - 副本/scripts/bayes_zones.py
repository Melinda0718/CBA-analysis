#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RQ3 位置单元（30 个「战术 × 区域」）纳入贝叶斯分层主模型。

与主模型（bayes_rq3.py）共用同一因变量、同一 ±1 球队效应、同一 Mundlak 分解，
只多做两件事：

1. 在 9 个占比之外加入 29 个「战术 × 区域」离差（丢 Putbacks·three 作参照），
   每个单元 = own_i - opp_i，按队内 SD 标准化；
2. 给位置块一个**可估计的收缩尺度** τ²（正态—逆伽马分层先验），
   代替原来手调 α 的 Ridge：位置系数整体向 0 收缩，收缩多少由数据决定。

同时用 WAIC 比较「占比」与「占比 + 位置」两个模型，避免用样本内 R² 自证。

输出
----
27_bayes_zone.csv       29 个位置单元的后验（每 SD）
28_bayes_waic.csv       两个模型的 WAIC / 有效参数
12_zone_within.csv      面板用的「相对本战术平均」位置效应（贝叶斯版）
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import bayes_rq3 as B

OUT = B.OUT
TAC = B.TAC
ZONES = ["basket", "mid", "three"]
SEEDS = [11, 12, 13, 14]
ITERS, BURN, THIN = 4000, 1000, 2


def zone_matrices(d: dict):
    df = d["df"]
    own = [f"own_i{k}" for k in range(1, 31)]
    opp = [f"opp_i{k}" for k in range(1, 31)]
    sd_w = {c: float(np.sqrt(np.mean((df[c] - df.groupby("team")[c].transform("mean")) ** 2)))
            for c in own}
    diff = np.column_stack([(df[own[k]] - df[opp[k]]) / sd_w[own[k]] for k in range(30)])
    keep = diff[:, :29]                       # 丢 Putbacks·three
    tab = pd.DataFrame(keep)
    tab["_t"] = d["team_codes"]
    mean_t = tab.groupby("_t").transform("mean").to_numpy(float)
    # 只保留队内离差：20 支球队装不下「9 个占比均值 + 29 个位置均值」共 38 个队级参数
    return keep - mean_t


def _slice_log_scale(logpdf, x0: float, rng, w: float = 0.7) -> float:
    """一维 slice sampler（Neal 2003），在 log τ 上抽；无需调步长。"""
    logy = logpdf(x0) - rng.exponential()
    u = rng.uniform(0.0, w)
    left, right = x0 - u, x0 + (w - u)
    for _ in range(200):
        if logpdf(left) <= logy:
            break
        left -= w
    for _ in range(200):
        if logpdf(right) <= logy:
            break
        right += w
    for _ in range(2000):
        x1 = rng.uniform(left, right)
        if logpdf(x1) >= logy:
            return x1
        if x1 < x0:
            left = x1
        else:
            right = x1
    return x0


def ess_chains(chains) -> float:
    """按链计算 ESS 后求和（Geyer 初始正序列，粗粒度但够诊断）。"""
    total = 0.0
    for x in chains:
        x = np.asarray(x, float)
        n = x.size
        if n < 8 or not np.any(x - x.mean()):
            total += float(n)
            continue
        x = x - x.mean()
        nfft = 1 << (2 * n - 1).bit_length()
        f = np.fft.rfft(x, nfft)
        ac = np.fft.irfft(f * np.conj(f), nfft)[:n] / n
        rho = ac / ac[0]
        s = 0.0
        for t in range(0, n - 1, 2):
            pair = rho[t] + rho[t + 1]
            if pair < 0:
                break
            s += pair
        total += float(n / (1.0 + 2.0 * s))
    return total


def gibbs_zone(X, y, Z, beta_sd, blocks: dict | None = None, seeds=SEEDS, iters=ITERS, burn=BURN,
               thin=THIN, ig=(0.01, 0.01), tau_prior=(0.5, 0.5), noncentered: bool = False):
    """Gibbs；blocks 给若干参数块各配一个可估计的收缩尺度 τ²。

    noncentered=True 时对（唯一的）block 用非中心化 ζ=τ·z（z~N(0,1)），
    τ 的条件分布不再共轭，改用一维 slice sampler；其余块仍为共轭更新。
    默认 False：本数据 τ² 后验约 0.5，中心化共轭的 ESS 反而更高；
    非中心化作为 τ² 接近 0 时的稳健性对照。
    """
    blocks = blocks or {}
    a0, b0 = ig
    ta, tb = tau_prior
    n, p = X.shape
    k = Z.shape[1]
    XtX = X.T @ X
    base_prec = 1.0 / np.asarray(beta_sd, float) ** 2
    idx = {name: np.asarray(ix, int) for name, ix in blocks.items()}
    use_nc = bool(noncentered and len(idx) == 1)
    if use_nc:
        name_nc, ix_nc = next(iter(idx.items()))
        mask_nc = np.ones(p, bool)
        mask_nc[ix_nc] = False
        Xo, Xb = X[:, mask_nc], X[:, ix_nc]
        sd_o = np.asarray(beta_sd, float)[mask_nc]
        p_o, m_nc = Xo.shape[1], len(ix_nc)
    tau2 = {name: 1.0 for name in idx}
    out_beta, out_w, out_s2, out_sw2, out_tau, out_ll = [], [], [], [], [], []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        w = np.zeros(k)
        base = y - X @ beta - Z @ w
        s2 = max(float(base @ base) / (n - p - k), 1.0)
        sw2 = max(float(w @ w) / max(k, 1), 1.0)
        if use_nc:
            tau = 1.0
            z = beta[ix_nc] / tau
            beta_o = beta[mask_nc]
            tau2[name_nc] = tau * tau
        b_draw, w_draw, s_draw, sw_draw, t_draw = [], [], [], [], []

        for it in range(iters):
            if use_nc:
                Xa = np.column_stack([Xo, tau * Xb])
                Da = np.concatenate([1.0 / sd_o ** 2, np.ones(m_nc)])
                V = np.linalg.inv(Xa.T @ Xa / s2 + np.diag(Da))
                mvec = V @ (Xa.T @ (y - Z @ w)) / s2
                V = (V + V.T) * 0.5
                draw = rng.multivariate_normal(mvec, V, check_valid="ignore")
                beta_o, z = draw[:p_o], draw[p_o:]
                beta = np.empty(p)
                beta[mask_nc] = beta_o
                beta[ix_nc] = tau * z
            else:
                prec0 = base_prec.copy()
                for name, ix in idx.items():
                    prec0[ix] = 1.0 / tau2[name]
                V = np.linalg.inv(XtX / s2 + np.diag(prec0))
                m = V @ (X.T @ (y - Z @ w)) / s2
                V = (V + V.T) * 0.5
                beta = rng.multivariate_normal(m, V, check_valid="ignore")

            r = y - X @ beta - Z @ w
            n_j = (Z * Z).sum(0)
            for j in range(k):
                zj = Z[:, j]
                num = float(zj @ r) + w[j] * float(n_j[j])
                prec = 1.0 / sw2 + float(n_j[j]) / s2
                new = num / s2 / prec
                r -= zj * (new - w[j])
                w[j] = new

            ssr = float(r @ r)
            s2 = (b0 + ssr / 2.0) / rng.gamma(a0 + n / 2.0, 1.0)
            sw2 = (b0 + float(w @ w) / 2.0) / rng.gamma(a0 + k / 2.0, 1.0)
            if use_nc:
                u = Xb @ z
                r_tau = r + tau * u
                ur, uu = float(u @ r_tau), float(u @ u)

                def logpdf(x, ur=ur, uu=uu):
                    if x < -30.0 or x > 30.0:
                        return -np.inf
                    t = np.exp(x)
                    return (ur / s2) * t - (uu / (2.0 * s2)) * t * t - 2.0 * ta * x - tb / (t * t)

                tau = float(np.exp(_slice_log_scale(logpdf, np.log(tau), rng)))
                beta[ix_nc] = tau * z
                tau2[name_nc] = tau * tau
            else:
                for name, ix in idx.items():
                    tau2[name] = (tb + float(beta[ix] @ beta[ix]) / 2.0) / \
                                 rng.gamma(ta + len(ix) / 2.0, 1.0)

            if it >= burn and (it - burn) % thin == 0:
                b_draw.append(beta.copy())
                w_draw.append(w.copy())
                s_draw.append(s2)
                sw_draw.append(sw2)
                t_draw.append([tau2[nm] for nm in idx])
        out_beta.append(np.asarray(b_draw))
        out_w.append(np.asarray(w_draw))
        out_s2.append(np.asarray(s_draw))
        out_sw2.append(np.asarray(sw_draw))
        out_tau.append(np.asarray(t_draw))

    return {"beta": np.concatenate(out_beta),
            "w": np.concatenate(out_w),
            "s2": np.concatenate(out_s2),
            "sw2": np.concatenate(out_sw2),
            "tau2": np.concatenate(out_tau),
            "chains": {"beta": out_beta, "w": out_w, "s2": out_s2,
                       "sw2": out_sw2, "tau2": out_tau}}


def waic(X, y, Z, f: dict, chunk: int = 500) -> tuple[float, float]:
    """WAIC = -2(lppd - p_waic)，逐点对数似然按 chunk 计算。"""
    beta, w, s2 = f["beta"], f["w"], f["s2"]
    S = len(s2)
    ll = np.empty((S, len(y)))
    for a in range(0, S, chunk):
        b = slice(a, min(a + chunk, S))
        mu = X @ beta[b].T + Z @ w[b].T          # (n, chunk)
        sd = np.sqrt(s2[b])
        ll[b] = (-0.5 * np.log(2 * np.pi) - np.log(sd)
                 - 0.5 * ((y[:, None] - mu) / sd) ** 2).T
    mx = ll.max(0)
    lppd = np.sum(mx + np.log(np.mean(np.exp(ll - mx), axis=0)))
    p_waic = np.sum(ll.var(0, ddof=1))
    return -2 * (lppd - p_waic), p_waic


def main() -> None:
    d = B.load()
    n = len(d["y"])
    base = np.column_stack([np.ones(n), d["home"], d["S"]])
    Ws, Bs = d["D_w"], d["D_b"]
    Wz = zone_matrices(d)
    Z = d["Z"]

    X1 = np.column_stack([base, Ws, Bs])
    X2 = np.column_stack([base, Ws, Bs, Wz])

    sd1 = [20, 10, 5] + [2.5] * 18 + [2.5] * 29
    zone_idx = list(range(3 + 18, 3 + 18 + 29))

    print("[m1] 占比模型 …")
    f1 = gibbs_zone(X1, d["y"], Z, sd1[:21])
    print("[m2] 占比 + 位置 …")
    f2 = gibbs_zone(X2, d["y"], Z, sd1, blocks={"zone_w": zone_idx})

    w1, p1 = waic(X1, d["y"], Z, f1)
    w2, p2 = waic(X2, d["y"], Z, f2)
    WAIC = pd.DataFrame([
        {"模型": "m1 占比", "WAIC": w1, "有效参数": p1, "ΔWAIC": 0.0},
        {"模型": "m2 占比+位置", "WAIC": w2, "有效参数": p2, "ΔWAIC": w2 - w1},
    ])
    WAIC.to_csv(os.path.join(OUT, "28_bayes_waic.csv"), index=False, encoding="utf-8-sig")
    print(WAIC.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    # 位置单元后验
    b2 = f2["beta"][:, zone_idx]
    rows = []
    for k in range(29):
        j, z = k // 3, k % 3
        v = b2[:, k]
        rows.append({"战术": TAC[j], "区域": ZONES[z],
                     "后验均值_每SD": float(v.mean()),
                     "2.5%": float(np.percentile(v, 2.5)),
                     "97.5%": float(np.percentile(v, 97.5)),
                     "P(>0)": float((v > 0).mean())})
    rows.append({"战术": "Putbacks", "区域": "three",
                 "后验均值_每SD": 0.0, "2.5%": 0.0, "97.5%": 0.0, "P(>0)": 0.5})
    ZC = pd.DataFrame(rows)
    ZC.to_csv(os.path.join(OUT, "27_bayes_zone.csv"), index=False, encoding="utf-8-sig")

    # 面板用：相对本战术平均（参照行记 0）
    rel = []
    for j, t in enumerate(TAC):
        sub = ZC[ZC["战术"] == t]
        vals = {r["区域"]: r["后验均值_每SD"] for _, r in sub.iterrows()}
        m = np.mean(list(vals.values()))
        for z in ZONES:
            rel.append({"战术": t, "区域": z, "相对平均_每SD": vals[z] - m})
    pd.DataFrame(rel).to_csv(os.path.join(OUT, "12_zone_within.csv"),
                             index=False, encoding="utf-8-sig")

    tau = f2["tau2"]
    tau_chains = [np.asarray(a)[:, 0] for a in f2["chains"]["tau2"]]
    rhat_tau = B.split_rhat(tau_chains)
    ess_tau = ess_chains(tau_chains)
    print(f"[tau] zone SD = {np.sqrt(tau[:,0]).mean():.3f} | "
          f"Rhat = {rhat_tau:.4f} | ESS = {ess_tau:.0f}")
    for label, X, f in [("m1", X1, f1), ("m2", X2, f2)]:
        mu = X @ f["beta"].mean(0) + Z @ f["w"].mean(0)
        r2 = float(np.var(mu) / (np.var(mu) + f["s2"].mean()))
        print(f"[R²] {label} = {r2:.3f}")
    with open(os.path.join(OUT, "28_bayes_waic_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"seeds": SEEDS, "iters": ITERS,
                   "tau_zone": float(np.sqrt(tau[:, 0]).mean()),
                   "tau_rhat": rhat_tau, "tau_ess": ess_tau}, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
