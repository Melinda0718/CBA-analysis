#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RQ3 规格对照：分层（RE）/ 固定效应（FE）/ 正交化（B）。

用途：检验「球队随机效应与队内战术离差共线」是否真的把 δ 压偏。
四个规格共用同一因变量、同一 within/between 分解、同一套先验：

  A  RE（当前主模型）      X=[1,home,S,within,between]  Z=±1 球队效应
  B  FE（哑变量，等价分层前的 within）  X=...+ z1..z19   Z=0
  C  RE-正交（B 方案）      within 先对 Z 投影取残差，再入模
  D  RE-宽先验            同 A，δ 先验 SD 2.5 → 5

输出：26_spec_comparison.csv
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import bayes_rq3 as B

OUT = B.OUT
TAC = B.TAC
SEEDS = [11, 12, 13, 14]


def fit(X, y, Z, beta_sd, label: str) -> dict:
    f = B.gibbs(X, y, Z, SEEDS, beta_sd, iters=4000)
    b = f["draws"]["beta"]
    c = B.contrast_draws(b)
    return {"label": label, "beta": b, "contrast": c, "r2": f["draws"]["r2"],
            "sw2": f["draws"]["sw2"], "s2": f["draws"]["s2"]}


def main() -> None:
    d = B.load()
    n = len(d["y"])
    base = np.column_stack([np.ones(n), d["home"], d["S"]])
    W, Bm, Z = d["D_w"], d["D_b"], d["Z"]

    # 正交化：去掉 within 中与球队效应设计（±1）共线的部分
    ZtZ_inv = np.linalg.pinv(Z.T @ Z)
    W_perp = W - Z @ (ZtZ_inv @ (Z.T @ W))
    removed = 1 - W_perp.var(0) / W.var(0)
    print("[orth] 各战术被投影掉的比例：", np.round(removed, 3))

    sd_common = [20, 10, 5] + [2.5] * 18
    specs = []

    Xa = np.column_stack([base, W, Bm])
    specs.append(fit(Xa, d["y"], Z, sd_common, "A RE（当前）"))

    Zfe = np.column_stack([base, W, Bm, Z[:, 1:]])
    sd_fe = [20, 10, 5] + [2.5] * 18 + [100.0] * (Z.shape[1] - 1)
    specs.append(fit(Zfe, d["y"], np.zeros((n, 1)), sd_fe, "B FE（±1 哑变量）"))

    Xc = np.column_stack([base, W_perp, Bm])
    specs.append(fit(Xc, d["y"], Z, sd_common, "C RE-正交"))

    sd_wide = [20, 10, 5] + [5.0] * 18
    specs.append(fit(Xa, d["y"], Z, sd_wide, "D RE-宽先验"))

    rows = []
    for s in specs:
        cut = s["contrast"][:, 7]
        pnr = s["contrast"][:, 1]
        rows.append({
            "规格": s["label"],
            "空切_对比": float(cut.mean()),
            "空切_2.5%": float(np.percentile(cut, 2.5)),
            "空切_97.5%": float(np.percentile(cut, 97.5)),
            "挡拆持球人_对比": float(pnr.mean()),
            "挡拆持球人_2.5%": float(np.percentile(pnr, 2.5)),
            "挡拆持球人_97.5%": float(np.percentile(pnr, 97.5)),
            "R2": float(s["r2"].mean()),
            "sigma_w": float(np.sqrt(s["sw2"]).mean()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "26_spec_comparison.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    # 规格间一致性：A 对 B/C 的差
    a, b, c = specs[0]["contrast"], specs[1]["contrast"], specs[2]["contrast"]
    print(f"[A-B] 空切 {a[:,7].mean()-b[:,7].mean():+.3f} | 挡拆 {a[:,1].mean()-b[:,1].mean():+.3f}")
    print(f"[A-C] 空切 {a[:,7].mean()-c[:,7].mean():+.3f} | 挡拆 {a[:,1].mean()-c[:,1].mean():+.3f}")

    with open(os.path.join(OUT, "26_spec_comparison_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"orth_removed_share": {TAC[i]: float(removed[i]) for i in range(9)},
                   "seeds": SEEDS, "iters": 3500}, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
