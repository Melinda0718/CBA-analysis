import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = r"C:\Users\gyz20\Desktop\CBA"
OUT = os.path.join(BASE, "RQ3_队内比较")
df = pd.read_csv(os.path.join(OUT, "20_bayes_coefficients.csv"))
CN = {"Transitions": "转换进攻", "Pick & Roll Ball Handler": "挡拆持球人",
      "Isolation": "面框单打", "Post up": "低位背打", "Spot up": "定点接球",
      "Off screen": "无球掩护", "Handoff": "手递手", "Cut": "空切",
      "Pick & Roll Roll Man": "挡拆顺下", "Putbacks": "二次进攻"}
d = df[df["战术"] != "Putbacks"].copy()
d["name"] = d["战术"].map(CN)
d = d.sort_values("对比_每SD")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=200)
y = np.arange(len(d))
ax.errorbar(d["对比_每SD"], y,
            xerr=[d["对比_每SD"] - d["对比_2.5%"], d["对比_97.5%"] - d["对比_每SD"]],
            fmt="o", color="#0072B5", ecolor="#9CC3DD", capsize=3, ms=5)
ax.axvline(0, color="#BC3C29", lw=1, ls="--")
ax.set_yticks(y); ax.set_yticklabels(d["name"], fontsize=9)
ax.set_xlabel("分差（分 / 队内标准差，95% 可信区间）", fontsize=9)
ax.set_title("RQ3：队内战术配置与分差", fontsize=11)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_rq3_forest.png"))
print("saved fig_rq3_forest.png")
