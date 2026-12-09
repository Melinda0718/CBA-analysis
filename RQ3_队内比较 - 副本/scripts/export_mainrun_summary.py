# -*- coding: utf-8 -*-
"""把 RQ3「notebook 主运行」的拟合/WAIC/PPC/OOS/稳定性读数导成一个 JSON，供面板读取。

为什么需要这个文件：面板原来直接读 `22_bayes_fit.csv` / `28_bayes_waic.csv` / `31_oos.csv`，
那是**存档运行**（R² 0.585、WAIC 6120.3、OOS 0.477），与论文正文的 notebook 主运行
（0.612 / 6123.8 / 0.474）不是同一次。这里把主运行的读数集中成一个文件，面板和正文从此同源。

数据来源（不手填）：
  - R² / 残差：notebook 单元的打印输出（cell "重跑：max Rhat …"）与表 3 的 markdown；
  - WAIC：`35_bayes_mix_waic.csv`（新先验口径，与正文 4.3.5 一致）；
  - PPC：`29_ppc_summary.csv`；
  - OOS：`40_transfer_metrics.csv` 的第一行（前半季→后半季）；
  - 分半同号：`41_coef_drift.csv`（九个 δ*）；
  - 位置显著格：`27b_bayes_zone_centered.csv`。

用法：python scripts/export_mainrun_summary.py
"""
import json
import os
import re
from datetime import datetime

import pandas as pd

RQ3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(RQ3, "CBA_RQ3_队内比较.ipynb")
OUT = os.path.join(RQ3, "44_mainrun_summary.json")


def parse_notebook():
    nb = json.load(open(NB, encoding="utf-8"))
    r2_full = lo = hi = resid = None
    r2_share = share_lo = share_hi = None
    resid_share = None
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code":
            for o in c.get("outputs", []):
                t = "".join(o.get("text", [])) if o.get("output_type") == "stream" else ""
                m = re.search(r"R²\s*=\s*([0-9.]+)\s*\[([0-9.]+),\s*([0-9.]+)\]\s*\|\s*残差 SD\s*=\s*([0-9.]+)", t)
                if m:
                    r2_full, lo, hi, resid = (float(x) for x in m.groups())
        elif c["cell_type"] == "markdown" and "占比（A：9 类战术）" in src:
            row = [ln for ln in src.splitlines() if "占比（A：9 类战术）" in ln][0]
            m = re.search(r"([0-9.]+)\s*\[([0-9.]+),\s*([0-9.]+)\]\s*\|\s*([0-9.]+)", row)
            if m:
                r2_share, share_lo, share_hi, resid_share = (float(x) for x in m.groups())
    assert r2_full and r2_share, (r2_full, r2_share)
    return dict(r2_share=r2_share, r2_share_lo=share_lo, r2_share_hi=share_hi,
                resid_share=resid_share,
                r2_full=r2_full, r2_full_lo=lo, r2_full_hi=hi, resid_full=resid)


def main():
    d = parse_notebook()

    waic = pd.read_csv(os.path.join(RQ3, "35_bayes_mix_waic.csv"), encoding="utf-8-sig").set_index("模型")
    d["waic_share"] = float(waic.loc["A only", "WAIC"])
    d["waic_full"] = float(waic.loc["A + mix", "WAIC"])
    d["dwaic"] = d["waic_full"] - d["waic_share"]

    ppc = pd.read_csv(os.path.join(RQ3, "29_ppc_summary.csv"), encoding="utf-8-sig").set_index("统计量")
    d["ppc_mean_p"] = float(ppc.loc["均值", "p_Bayes"])
    d["ppc_sd_p"] = float(ppc.loc["SD", "p_Bayes"])

    oos = pd.read_csv(os.path.join(RQ3, "40_transfer_metrics.csv"), encoding="utf-8-sig")
    row = oos[oos["切分"].astype(str).str.startswith("前半季")].iloc[0]
    d["oos_r2"] = float(row["R2"])
    d["oos_rmse"] = float(row["RMSE"])
    d["oos_cover"] = float(row["覆盖率"])
    d["oos_n"] = int(row["n_test"])

    dr = pd.read_csv(os.path.join(RQ3, "41_coef_drift.csv"), encoding="utf-8-sig")
    same = ((dr["前半季"] > 0) == (dr["后半季"] > 0))
    d["half_consistent"] = int(same.sum())
    d["half_total"] = int(len(dr))

    zone = pd.read_csv(os.path.join(RQ3, "27b_bayes_zone_centered.csv"), encoding="utf-8-sig")
    d["zone_sig_n"] = int(zone["显著"].fillna(False).astype(bool).sum())
    d["zone_n"] = int(len(zone))

    d["run"] = "notebook"
    d["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    d["sources"] = {
        "r2_and_resid": "CBA_RQ3_队内比较.ipynb（cell 打印输出 + 表 3）",
        "waic": "35_bayes_mix_waic.csv",
        "ppc": "29_ppc_summary.csv",
        "oos": "40_transfer_metrics.csv（前半季→后半季）",
        "half_consistency": "41_coef_drift.csv",
        "zone_sig": "27b_bayes_zone_centered.csv",
    }
    d["note"] = ("panel 与论文 4.3.5 / 表 A7 的 notebook 行同源；"
                 "22_bayes_fit.csv / 28_bayes_waic.csv / 31_oos.csv 是存档运行，不要再用。")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
        f.write("\n")
    for k, v in d.items():
        if k in ("sources", "note"):
            continue
        print(f"  {k:16s} {v}")


if __name__ == "__main__":
    main()
