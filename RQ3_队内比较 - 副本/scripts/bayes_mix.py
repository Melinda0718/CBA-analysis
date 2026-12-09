#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RQ3「总量 + 位置」可分离版：把 B 从「share×mix 乘积」改成「战术内 mix 比例」。

旧写法 u = share × zonemix 与 share 共线，总量系数被拆散；
新写法直接用品类内比例 mix_jz = u_jz / share_j（三区之和 = 1，每战术丢一区 → 2 个自由项），
share 与 mix 不再共线，可以同时报「打多打少」和「往哪打」。

模型：X = [1, home, S, A_within(9), A_between(9), mix_within(20)]
      mix 块共享一个可估计的收缩尺度 τ。

输出
----
34_bayes_mix_coefficients.csv   mix 系数（相对本战术平均）
35_bayes_mix_waic.csv           A-only vs A+mix 的 WAIC
36_bayes_share_compare.csv      A 的 δ 在两个模型下的对照
12_zone_within.csv              面板用（mix 版）
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import bayes_rq3 as B
import bayes_zones as Z

OUT = B.OUT
TAC = B.TAC
ZONES = ["basket", "mid", "three"]
SEEDS = [11, 12, 13, 14]
SD = [20, 10, 5] + [2.5] * 18 + [2.5] * 20


def mix_matrices(d: dict):
    df = d["df"]
    own_s = [f"own_s{i+1}" for i in range(10)]
    opp_s = [f"opp_s{i+1}" for i in range(10)]
    own_i = [f"own_i{k}" for k in range(1, 31)]
    opp_i = [f"opp_i{k}" for k in range(1, 31)]

    own = np.column_stack([df[own_i[k]] / df[own_s[k // 3]].clip(lower=1e-6)
                           for k in range(30)])
    opp = np.column_stack([df[opp_i[k]] / df[opp_s[k // 3]].clip(lower=1e-6)
                           for k in range(30)])
    diff = own - opp
    # 每战术丢 "three"（索引 2,5,8,...）
    keep = [k for k in range(30) if k % 3 != 2]
    D = diff[:, keep]

    _tab = pd.DataFrame(D)
    _tab["_t"] = d["team_codes"]
    sd = np.sqrt(np.mean((D - _tab.groupby("_t").transform("mean").to_numpy()) ** 2, axis=0))
    sd = np.where(sd <= 0, 1.0, sd)
    tab = pd.DataFrame(D)
    tab["_t"] = d["team_codes"]
    mean_t = tab.groupby("_t").transform("mean").to_numpy(float)
    W = (D - mean_t) / sd
    return W, keep


def main(noncentered: bool = False) -> None:
    d = B.load()
    n = len(d["y"])
    print(f"[mode] noncentered = {noncentered}")
    base = np.column_stack([np.ones(n), d["home"], d["S"]])
    X1 = np.column_stack([base, d["D_w"], d["D_b"]])
    Wmix, keep = mix_matrices(d)
    X3 = np.column_stack([X1, Wmix])
    mix_idx = list(range(21, 21 + Wmix.shape[1]))

    print("[m1] A only …")
    f1 = Z.gibbs_zone(X1, d["y"], d["Z"], SD[:21], seeds=SEEDS)
    print("[m3] A + mix …")
    f3 = Z.gibbs_zone(X3, d["y"], d["Z"], SD, blocks={"mix": mix_idx}, seeds=SEEDS,
                      noncentered=noncentered)

    # WAIC
    def waic(X, f):
        mu = np.empty((len(f["beta"]), len(d["y"])))
        for a in range(0, len(f["beta"]), 400):
            b = slice(a, min(a + 400, len(f["beta"])))
            mu[b] = (X @ f["beta"][b].T + d["Z"] @ f["w"][b].T).T
        s2 = f["s2"]
        ll = (-0.5 * np.log(2 * np.pi) - 0.5 * np.log(s2)[:, None]
              - 0.5 * (d["y"][None, :] - mu) ** 2 / s2[:, None])
        mx = ll.max(0)
        lppd = np.sum(mx + np.log(np.exp(ll - mx).mean(0)))
        p = np.sum(ll.var(0, ddof=1))
        return -2 * (lppd - p), p

    w1, p1 = waic(X1, f1)
    w3, p3 = waic(X3, f3)
    W = pd.DataFrame([{"模型": "A only", "WAIC": w1, "有效参数": p1, "ΔWAIC": 0.0},
                      {"模型": "A + mix", "WAIC": w3, "有效参数": p3, "ΔWAIC": w3 - w1}])
    W.to_csv(os.path.join(OUT, "35_bayes_mix_waic.csv"), index=False, encoding="utf-8-sig")
    print(W.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    c1 = B.contrast_draws(f1["beta"])
    c3 = B.contrast_draws(f3["beta"])
    rows = []
    for j, t in enumerate(TAC):
        rows.append({"战术": t, "A_only": c1[:, j].mean(), "A_only_2.5%": np.percentile(c1[:, j], 2.5),
                     "A_only_97.5%": np.percentile(c1[:, j], 97.5),
                     "A_mix": c3[:, j].mean(), "A_mix_2.5%": np.percentile(c3[:, j], 2.5),
                     "A_mix_97.5%": np.percentile(c3[:, j], 97.5)})
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(OUT, "36_bayes_share_compare.csv"), index=False, encoding="utf-8-sig")
    print(C.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))

    # 主表（A+mix）覆盖 20_bayes_coefficients.csv，供面板与文档引用
    raw = np.zeros((c3.shape[0], 10))
    raw[:, :9] = f3["beta"][:, 3:12]
    rows = []
    for j, t in enumerate(TAC):
        r, c = raw[:, j], c3[:, j]
        pos = float((r > 0).mean()) if j < 9 else float("nan")
        neg = float((r < 0).mean()) if j < 9 else float("nan")
        rows.append({"战术": t, "后验均值_每SD": float(r.mean()), "SD": float(r.std(ddof=1)),
                     "2.5%": float(np.percentile(r, 2.5)), "97.5%": float(np.percentile(r, 97.5)),
                     "P(>0)": pos, "P(<0)": neg,
                     "对比_每SD": float(c.mean()),
                     "对比_2.5%": float(np.percentile(c, 2.5)),
                     "对比_97.5%": float(np.percentile(c, 97.5)),
                     "P(对比>0)": float((c > 0).mean()),
                     "对比_每pp": float(c.mean() / d["sd_w"][f"own_s{j+1}"])})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "20_bayes_coefficients.csv"),
                              index=False, encoding="utf-8-sig")

    # mix 系数（相对本战术平均）
    bm = f3["beta"][:, mix_idx]
    rows = []
    for j, t in enumerate(TAC):
        idx = [j * 2 + 0, j * 2 + 1]          # basket, mid；three 为参照 0
        est = [bm[:, idx[0]].mean(), bm[:, idx[1]].mean(), 0.0]
        lo = [np.percentile(bm[:, idx[0]], 2.5), np.percentile(bm[:, idx[1]], 2.5), 0.0]
        hi = [np.percentile(bm[:, idx[0]], 97.5), np.percentile(bm[:, idx[1]], 97.5), 0.0]
        m = np.mean(est)
        for z in range(3):
            rows.append({"战术": t, "区域": ZONES[z], "后验均值_每SD": est[z],
                         "2.5%": lo[z], "97.5%": hi[z],
                         "相对平均_每SD": est[z] - m})
    M = pd.DataFrame(rows)
    M.to_csv(os.path.join(OUT, "34_bayes_mix_coefficients.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(M[["战术", "区域", "相对平均_每SD"]]).to_csv(
        os.path.join(OUT, "12_zone_within.csv"), index=False, encoding="utf-8-sig")

    print(f"[τ_mix] {np.sqrt(f3['tau2'][:, 0]).mean():.3f}")
    tau_chains = [np.asarray(a)[:, 0] for a in f3["chains"]["tau2"]]
    print(f"[tau2] Rhat = {B.split_rhat(tau_chains):.4f} | "
          f"ESS = {Z.ess_chains(tau_chains):.0f}")
    with open(os.path.join(OUT, "37_tau_diagnostics.json"), "w", encoding="utf-8") as fh:
        json.dump({"rhat": float(B.split_rhat(tau_chains)),
                   "ess": float(Z.ess_chains(tau_chains)),
                   "tau_sd_mean": float(np.sqrt(f3["tau2"][:, 0]).mean()),
                   "noncentered": bool(noncentered)},
                  fh, ensure_ascii=False, indent=2)
    ex = int(((M["2.5%"] > 0) | (M["97.5%"] < 0)).sum())
    print(f"[mix] 区间不含 0：{ex}/30")
    top = M[M["区域"] != "three"].reindex(
        M[M["区域"] != "three"]["相对平均_每SD"].abs().sort_values(ascending=False).index).head(6)
    print(top.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--noncentered", action="store_true",
                    help="non-centered zeta=tau*z + slice sampler; useful when tau2 is near 0 "
                         "(on this data ESS is slightly lower)")
    main(noncentered=ap.parse_args().noncentered)
