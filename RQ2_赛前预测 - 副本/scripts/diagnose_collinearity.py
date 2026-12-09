# -*- coding: utf-8 -*-
"""RQ2b 共线审计：S_pre 与 30 个 lag 特征到底多共线？压缩后会不会有增量？

输出 `../20_collinearity_audit.csv`，回答三个质疑：
  1. 「S 与 30 个 lag 强共线」——有多强？(R²、VIF、条件数)
  2. 「共线下把两者放一起，检验还有效吗？」——嵌套检验对参数化是否不变
  3. 「是不是 30 维太吵？压成主成分会不会有增量？」——S + PC1..k 的时间折 CV
"""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

BASE = os.environ.get("CBA_BASE", r"C:\Users\gyz20\Desktop\CBA")
OUT = os.environ.get("CBA_RQ2B_OUT", os.path.join(BASE, "RQ2_赛前预测"))

D = pd.read_csv(os.path.join(OUT, "00_design_matrix_lag.csv"))
P = pd.read_csv(os.path.join(OUT, "08_time_oof_predictions.csv"))
LAG = [c for c in D.columns if c.startswith("lag_diff_INT_")]
ALL_LAG = [c for c in D.columns if c.startswith("lag_")]
S = D["S_pre"].to_numpy(float)
FOLD = P["time_fold"].to_numpy(int)
y = P["y"].to_numpy(int)


def vif(X):
    Z = (X - X.mean(0)) / X.std(0)
    out = []
    for j in range(Z.shape[1]):
        A = np.column_stack([np.ones(len(Z)), np.delete(Z, j, axis=1)])
        b, *_ = np.linalg.lstsq(A, Z[:, j], rcond=None)
        r2 = 1 - (Z[:, j] - A @ b).var() / Z[:, j].var()
        out.append(1 / (1 - r2))
    return np.array(out)


rows = []
for label, cols in [("S + 30 lag_INT（主分析）", ["S_pre"] + LAG),
                    ("S + 40 lag 列（不采用）", ["S_pre"] + ALL_LAG)]:
    X = D[cols].to_numpy(float)
    Xc = np.column_stack([np.ones(len(S)), X[:, 1:]])
    beta, *_ = np.linalg.lstsq(Xc, S, rcond=None)
    r2 = float(1 - (S - Xc @ beta).var() / S.var())
    v = vif(X)
    Z = (X - X.mean(0)) / X.std(0)
    for metric, val in [("S 对战术块的 R²", r2), ("VIF(S)", 1 / (1 - r2)),
                        ("VIF 中位", float(np.median(v))), ("VIF 最大", float(v.max())),
                        ("VIF>10 的列数", int((v > 10).sum())),
                        ("条件数", float(np.linalg.cond(Z)))]:
        rows.append({"检查项": "设计矩阵", "子项": label, "指标": metric, "数值": val})

# 块检验：原始 vs 对 S 正交化
X = D[LAG].to_numpy(float)
B = np.column_stack([np.ones(len(S)), S])
beta, *_ = np.linalg.lstsq(B, X, rcond=None)
Xres = X - B @ beta
df = pd.DataFrame({"win": y, "S": S})
df = pd.concat([df, pd.DataFrame(X, columns=[f"l{j}" for j in range(X.shape[1])]),
                pd.DataFrame(Xres, columns=[f"r{j}" for j in range(X.shape[1])])], axis=1)
for tag, prefix in [("原始 B_lag", "l"), ("对 S 正交化后", "r")]:
    mf = smf.ols("win ~ S + " + " + ".join(f"{prefix}{j}" for j in range(X.shape[1])), data=df).fit()
    mr = smf.ols("win ~ S", data=df).fit()
    tab = anova_lm(mr, mf)
    rows += [{"检查项": "块检验", "子项": tag, "指标": "偏 F", "数值": float(tab["F"].iloc[1])},
             {"检查项": "块检验", "子项": tag, "指标": "p", "数值": float(tab["Pr(>F)"].iloc[1])},
             {"检查项": "块检验", "子项": tag, "指标": "ΔR²", "数值": float(mf.rsquared - mr.rsquared)}]

# 压缩：S + PC1..k 的时间折 CV
def cv_pca(k):
    oof = np.full(len(y), np.nan)
    for f in range(1, 6):
        tr, te = FOLD < f, FOLD == f
        Z = D[LAG].to_numpy(float)
        sc = StandardScaler().fit(Z[tr])
        pca = PCA(n_components=k, random_state=0).fit(sc.transform(Z[tr]))
        Xtr = np.column_stack([S[tr], pca.transform(sc.transform(Z[tr]))])
        Xte = np.column_stack([S[te], pca.transform(sc.transform(Z[te]))])
        s2 = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=0.002, penalty="l2", solver="lbfgs", max_iter=3000).fit(s2.transform(Xtr), y[tr])
        oof[te] = clf.predict_proba(s2.transform(Xte))[:, 1]
    return [float(roc_auc_score(y[FOLD == f], oof[FOLD == f])) for f in range(1, 6)]


base = []
for f in range(1, 6):
    tr, te = FOLD < f, FOLD == f
    clf = LogisticRegression(C=0.002, penalty="l2", solver="lbfgs", max_iter=3000).fit(S[tr, None], y[tr])
    base.append(float(roc_auc_score(y[te], clf.decision_function(S[te, None]))))
rows.append({"检查项": "压缩后 CV", "子项": "S 单独", "指标": "时间折 AUC 均值", "数值": float(np.mean(base))})
rows.append({"检查项": "压缩后 CV", "子项": "S 单独", "指标": "逐折", "数值": float("nan")})
for k in (1, 2, 3, 5):
    m = float(np.mean(cv_pca(k)))
    rows.append({"检查项": "压缩后 CV", "子项": f"S + PC1..{k}", "指标": "时间折 AUC 均值", "数值": m})
    rows.append({"检查项": "压缩后 CV", "子项": f"S + PC1..{k}", "指标": "相对 S", "数值": m - float(np.mean(base))})
full = cv_pca(30)
rows.append({"检查项": "压缩后 CV", "子项": "S + 30 维 PCA 旋转", "指标": "时间折 AUC 均值", "数值": float(np.mean(full))})
rows.append({"检查项": "压缩后 CV", "子项": "S + 30 维 PCA 旋转", "指标": "相对 S", "数值": float(np.mean(full) - np.mean(base))})

AUD = pd.DataFrame(rows)
AUD.to_csv(os.path.join(OUT, "20_collinearity_audit.csv"), index=False, encoding="utf-8-sig")
print(AUD[AUD["指标"] != "逐折"].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
