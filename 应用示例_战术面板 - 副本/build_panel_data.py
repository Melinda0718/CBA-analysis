# -*- coding: utf-8 -*-
"""应用示例：战术面板：数据构建脚本。

从 RQ1（风格分组 / 10 类战术占比）与 RQ3（队内关联系数 / 位置效应）
的既有产物生成 panel_data.json，供 app.py（Streamlit）与 make_preview.py 使用。

不新增模型、不新增显著性检验；只做描述统计与面板所需的聚合。

用法：
    python build_panel_data.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RQ1 = BASE / "RQ1_无监督聚类"
RQ3 = BASE / "RQ3_队内比较"
OUT = Path(__file__).resolve().parent / "panel_data.json"

TACTICS = [
    "Transitions",
    "Pick & Roll Ball Handler",
    "Isolation",
    "Post up",
    "Spot up",
    "Off screen",
    "Handoff",
    "Cut",
    "Pick & Roll Roll Man",
    "Putbacks",
]
TACTIC_CN = {
    "Transitions": "转换进攻",
    "Pick & Roll Ball Handler": "挡拆持球",
    "Isolation": "面框单打",
    "Post up": "低位背打",
    "Spot up": "定点接投",
    "Off screen": "无球掩护",
    "Handoff": "手递手",
    "Cut": "空切",
    "Pick & Roll Roll Man": "挡拆顺下",
    "Putbacks": "二次进攻",
}
TACTIC_SHORT = {
    "Transitions": "转换",
    "Pick & Roll Ball Handler": "挡拆持球",
    "Isolation": "单打",
    "Post up": "背打",
    "Spot up": "定点",
    "Off screen": "无球掩护",
    "Handoff": "手递手",
    "Cut": "空切",
    "Pick & Roll Roll Man": "挡拆顺下",
    "Putbacks": "二次进攻",
}
ZONES = ["basket", "mid", "three"]
ZONE_CN = {"basket": "篮下", "mid": "中距", "three": "三分"}

FAMILIES = {
    "挡拆驱动": ["Pick & Roll Ball Handler", "Pick & Roll Roll Man"],
    "转换单打": ["Transitions", "Isolation"],
    "无球联动": ["Spot up", "Off screen", "Handoff", "Post up", "Cut"],
}
STYLE_DESC = {
    "挡拆驱动": "以持球挡拆发起，顺下与外弹终结比重高；更依赖半场阵地的连续掩护。",
    "转换单打": "转换与面框单打占比高；节奏更快，回合更依赖个人创造与早攻。",
    "无球联动": "定点、无球掩护、手递手和低位比重高；更多无球跑动与强弱侧联动。",
}
STYLE_ORDER = ["挡拆驱动", "转换单打", "无球联动"]


def pct_rank(series: pd.Series) -> pd.Series:
    """0–100 的联盟百分位（20 队，最小为 0，最大为 100）。"""
    return series.rank(pct=True, method="average").sub(0.5 / len(series)).mul(100 / (1 - 1 / len(series)))


def family_scores(team_share: pd.DataFrame) -> pd.DataFrame:
    """三族（挡拆 / 转换单打 / 无球）占比及跨队 z 分数。

    三族内部包含的战术数不同，直接比较原始份额会被“无球族”5 个战术
    天然更大的总量带偏，因此统一转成跨队 z 分数后再比。
    """
    fam = pd.DataFrame(
        {
            "挡拆驱动": team_share[FAMILIES["挡拆驱动"]].sum(axis=1),
            "转换单打": team_share[FAMILIES["转换单打"]].sum(axis=1),
            "无球联动": team_share[FAMILIES["无球联动"]].sum(axis=1),
        }
    )
    z = (fam - fam.mean()) / fam.std(ddof=0)
    return pd.concat({"share": fam, "z": z}, axis=1)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stamp(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


def main() -> None:
    labels = pd.read_csv(RQ1 / "06_cluster_labels.csv")
    matrix = pd.read_csv(RQ3 / "00_team_game_matrix.csv")
    # RQ3 主推断已切换到贝叶斯分层；缺文件时回退到 OLS 对照版
    coef_path = RQ3 / "20_bayes_coefficients.csv"
    if not coef_path.exists():
        coef_path = RQ3 / "03_margin_coefficients.csv"
    coef = pd.read_csv(coef_path)

    # 位置效应：优先用完整模型（A+mix）的“相对本战术平均”后验
    zone_path = RQ3 / "27b_bayes_zone_centered.csv"
    if not zone_path.exists():
        zone_path = RQ3 / "12_zone_within.csv"
    zone = pd.read_csv(zone_path)

    # RQ3 的稳健性与拟合诊断（缺文件则留空，不阻断面板）
    def _read(name: str) -> pd.DataFrame | None:
        p = RQ3 / name
        return pd.read_csv(p) if p.exists() else None

    stab = _read("30_half_stability.csv")
    fit = _read("22_bayes_fit.csv")
    waic = _read("28_bayes_waic.csv")
    ppc = _read("29_ppc_summary.csv")
    oos = _read("31_oos.csv")
    spec = _read("26_spec_comparison.csv")
    robust_t = _read("32_bayes_t_coefficients.csv")

    # 主口径：notebook 主运行的汇总（由 scripts/export_mainrun_summary.py 生成）。
    # 有它就以它为准；22/28/31 是存档运行，只在缺文件时兜底。
    mainrun = None
    _mr = RQ3 / "44_mainrun_summary.json"
    if _mr.exists():
        mainrun = json.loads(_mr.read_text(encoding="utf-8"))

    teams = sorted(labels["team"].unique())
    league_share = labels[TACTICS].mean()
    team_share = labels.groupby("team")[TACTICS].mean().loc[teams]

    # --- 球队风格：三族 z 分数最高的一族 = 主导风格（规则分组） ---
    # 说明：20 支球队的三族构成差异很细，CLR + K-means 会退化成 5/13/2 的不均衡簇，
    # 且簇内主导族不稳定；面板改用可解释的“主导族”规则，RQ1 的聚类结果仍作对照。
    fam = family_scores(team_share)
    famz = fam["z"]
    team_style = famz.idxmax(axis=1)
    style_strength = famz.max(axis=1)
    style_second = famz.apply(lambda r: r.drop(r.idxmax()).max(), axis=1)

    styles_payload_teams: dict[str, list[str]] = {}
    for t in teams:
        styles_payload_teams.setdefault(str(team_style[t]), []).append(t)
    styles = [s for s in STYLE_ORDER if s in styles_payload_teams]

    # --- 球队赛季战绩 ---
    win_rate = labels.groupby("team")["win"].mean()
    games_n = labels.groupby("team").size()
    wins_n = labels.groupby("team")["win"].sum()
    margin = matrix.groupby("team")["margin"].mean()

    # --- 赛季口径：主客 / 前半季（按联盟日期中位数切）/ 月度走势 ---
    # 数据是“球队—场次”级，没有节次与赛中比分；能真实切开的只有主客、时间、对手。
    # 战绩与日期取 RQ3 矩阵，战术占比取 RQ1 标签（与画像同一口径，避免两套数字打架）。
    lg = labels.merge(
        matrix[["game_id", "team", "date", "home", "margin"]],
        on=["game_id", "team"], how="left",
    )
    lg["date"] = pd.to_datetime(lg["date"])
    cutoff = lg["date"].median()
    lg["half"] = (lg["date"] <= cutoff).map({True: "h1", False: "h2"})
    lg["venue"] = (lg["home"] == 1).map({True: "home", False: "away"})
    lg["month"] = lg["date"].dt.strftime("%Y-%m")

    def agg(sub: pd.DataFrame) -> dict[str, float]:
        if not len(sub):
            return {"games": 0, "wins": 0, "avg_margin": 0.0, "cut": 0.0, "pnr": 0.0,
                    "profile": {k: 0.0 for k in TACTICS}}
        return {
            "games": int(len(sub)),
            "wins": int(sub["win"].sum()),
            "avg_margin": float(sub["margin"].mean()),
            "cut": float(sub["Cut"].mean()),
            "pnr": float(sub["Pick & Roll Ball Handler"].mean()),
            "profile": {k: float(sub[k].mean()) for k in TACTICS},
        }

    VENUE_KEYS = ["all", "home", "away"]
    HALF_KEYS = ["all", "h1", "h2"]

    def combos(sub: pd.DataFrame) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for v in VENUE_KEYS:
            for h in HALF_KEYS:
                s = sub if v == "all" else sub[sub["venue"] == v]
                if h != "all":
                    s = s[s["half"] == h]
                out[f"{v}_{h}"] = agg(s)
                if h == "all":
                    out[v] = out[f"{v}_{h}"]      # 兼容旧键：home / away / all
        for h in HALF_KEYS[1:]:
            out[h] = out[f"all_{h}"]
        return out

    splits: dict[str, dict[str, dict]] = {}
    for t in teams:
        splits[t] = combos(lg[lg["team"] == t])
    league_splits = combos(lg)

    # --- 口径下的“战术 × 区域”结构（热图叠加用） ---
    mx = matrix.copy()
    mx["date"] = pd.to_datetime(mx["date"])
    mx["venue"] = (mx["home"] == 1).map({True: "home", False: "away"})
    mx["half"] = (mx["date"] <= cutoff).map({True: "h1", False: "h2"})

    def zone_mix_at(sub: pd.DataFrame) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for i, tac in enumerate(TACTICS):
            denom = float(sub[f"own_s{i + 1}"].sum())
            if denom <= 0:
                out[tac] = {z: 0.0 for z in ZONES}
                continue
            vals = {z: float(sub[f"own_i{i * 3 + j + 1}"].sum()) / denom for j, z in enumerate(ZONES)}
            tot = sum(vals.values()) or 1.0
            out[tac] = {z: vals[z] / tot for z in ZONES}
        return out

    for t in teams:
        sub_mx = mx[mx["team"] == t]
        for v in VENUE_KEYS:
            for h in HALF_KEYS:
                s = sub_mx if v == "all" else sub_mx[sub_mx["venue"] == v]
                if h != "all":
                    s = s[s["half"] == h]
                splits[t][f"{v}_{h}"]["zone_mix"] = zone_mix_at(s)

    months = sorted(lg["month"].unique())
    monthly: dict[str, list[dict]] = {}
    for t in teams:
        sub = lg[lg["team"] == t]
        monthly[t] = [{"month": m, **{k: v for k, v in agg(sub[sub["month"] == m]).items() if k != "profile"}} for m in months]
    league_monthly = [{"month": m, **{k: v for k, v in agg(lg[lg["month"] == m]).items() if k != "profile"}} for m in months]

    # --- 每队每个战术的区域习惯：sum(i_k) / sum(share) ---
    zone_mix: dict[str, dict[str, dict[str, float]]] = {}
    for t in teams:
        sub = matrix[matrix["team"] == t]
        zmix = {}
        for i, tac in enumerate(TACTICS):
            s_col = f"own_s{i + 1}"
            denom = float(sub[s_col].sum())
            if denom <= 0:
                zmix[tac] = {z: 1 / 3 for z in ZONES}
                continue
            vals = {z: float(sub[f"own_i{i * 3 + j + 1}"].sum()) / denom for j, z in enumerate(ZONES)}
            tot = sum(vals.values()) or 1.0
            zmix[tac] = {z: vals[z] / tot for z in ZONES}
        zone_mix[t] = zmix

    # --- 风格对位战绩：每场主客各取球队风格 ---
    game = labels[["game_id", "side", "team", "win"]].copy()
    game["style"] = game["team"].map(team_style)
    game["margin_abs"] = game["game_id"].map(
        matrix.assign(abs_margin=matrix["margin"].abs()).groupby("game_id")["abs_margin"].first()
    )
    home = game[game["side"] == "home"].set_index("game_id")
    away = game[game["side"] == "away"].set_index("game_id")
    pair: dict[str, dict[str, dict]] = {}

    def bucket(m: float) -> str:
        if m <= 5:
            return "1-5"
        if m <= 10:
            return "6-10"
        if m <= 20:
            return "11-20"
        return "21+"

    for gid in home.index:
        hs, as_ = home.at[gid, "style"], away.at[gid, "style"]
        hw = int(home.at[gid, "win"]) == 1
        m = float(home.at[gid, "margin_abs"])
        for a, b, won in ((hs, as_, hw), (as_, hs, not hw)):
            rec = pair.setdefault(a, {}).setdefault(
                b, {"games": 0, "wins": 0, "buckets": {k: {"games": 0, "wins": 0} for k in ["1-5", "6-10", "11-20", "21+"]}}
            )
            rec["games"] += 1
            rec["wins"] += int(won)
            bk = bucket(m)
            rec["buckets"][bk]["games"] += 1
            rec["buckets"][bk]["wins"] += int(won)

    matchup = {}
    for a, opponents in pair.items():
        matchup[a] = {}
        for b, rec in opponents.items():
            matchup[a][b] = {
                "games": rec["games"],
                "wins": rec["wins"],
                "win_rate": rec["wins"] / rec["games"] if rec["games"] else None,
                "buckets": rec["buckets"],
            }

    # --- RQ3 系数与位置效应 ---
    stab_idx = stab.set_index("战术") if stab is not None and "战术" in stab.columns else None
    robust_idx = robust_t.set_index("战术") if robust_t is not None and "战术" in robust_t.columns else None

    coef_map = {}
    bayes = "对比_每SD" in coef.columns
    for _, r in coef.iterrows():
        tac = r["战术"]
        if bayes:                      # 贝叶斯后验：区间本身就在 SD 尺度上
            per_sd = float(r["对比_每SD"])
            per_pp = float(r["对比_每pp"])
            lo_sd, hi_sd = float(r["对比_2.5%"]), float(r["对比_97.5%"])
            p_pos = float(r["P(对比>0)"])
            p = 2.0 * min(p_pos, 1.0 - p_pos)
        else:                          # 旧 OLS：区间是每 1pp
            per_pp = float(r["对比_每pp"])
            per_sd = float(r["每SD"])
            k = per_sd / per_pp if abs(per_pp) > 1e-12 else 0.0
            lo_sd, hi_sd = float(r["CI_2.5%"]) * k, float(r["CI_97.5%"]) * k
            p = float(r["p"])
            p_pos = 1.0 - p / 2 if per_sd > 0 else p / 2
        ratio = per_pp / per_sd if abs(per_sd) > 1e-12 else 0.0

        stable = None
        half_diff = None
        if stab_idx is not None and tac in stab_idx.index:
            stable = bool(stab_idx.loc[tac, "方向一致"])
            half_diff = float(stab_idx.loc[tac, "差"])

        robust_sig = None
        robust_same = None
        if robust_idx is not None and tac in robust_idx.index:
            rlo, rhi = float(robust_idx.loc[tac, "2.5%"]), float(robust_idx.loc[tac, "97.5%"])
            robust_sig = bool(rlo > 0 or rhi < 0)
            robust_same = bool((float(robust_idx.loc[tac, "对比_每SD"]) > 0) == (per_sd > 0))

        coef_map[tac] = {
            "per_pp": per_pp,
            "per_sd": per_sd,
            "ci_lo": lo_sd * ratio,
            "ci_hi": hi_sd * ratio,
            "ci_lo_sd": lo_sd,
            "ci_hi_sd": hi_sd,
            "p": p,
            "p_pos": p_pos,
            "stable": stable,
            "half_diff": half_diff,
            "robust_sig": robust_sig,
            "robust_same": robust_same,
            "significant": bool(lo_sd > 0 or hi_sd < 0),
        }

    zone_map: dict[str, dict[str, float]] = {}
    zone_sig: dict[str, dict[str, bool]] = {}
    for _, r in zone.iterrows():
        tac, z = r["战术"], r["区域"]
        zone_map.setdefault(tac, {})[z] = float(r["相对平均_每SD"] if "相对平均_每SD" in zone.columns else r["相对平均"])
        if "显著" in zone.columns:
            zone_sig.setdefault(tac, {})[z] = bool(r["显著"])
        elif "2.5%" in zone.columns and "97.5%" in zone.columns:
            lo, hi = float(r["2.5%"]), float(r["97.5%"])
            zone_sig.setdefault(tac, {})[z] = bool(lo > 0 or hi < 0)
        else:
            zone_sig.setdefault(tac, {})[z] = False

    # 位置层：论文表 4 只认 6 个 CrI 不含 0 的格子，其余 24 格不作解读
    zone_cells = [
        {"tactic": tac, "zone": z, "effect": float(zone_map[tac][z])}
        for tac, zs in zone_sig.items()
        for z, ok in zs.items()
        if ok and tac in zone_map and z in zone_map[tac]
    ]
    zone_cells.sort(key=lambda d: -abs(d["effect"]))

    # RQ2：赛前没有增量（论文 4.2.2）。面板只用来划边界，不参与任何计算。
    rq2 = {
        "auc_s": 0.807,
        "auc_s_range": [0.722, 0.944],
        "delta_auc": [-0.030, -0.025],
        "collin_r2": 0.828,
        "vif": 5.82,
        "n_test": 240,
        "note": "滚动起点 5 折、240 场留出；加入滞后战术占比后 ΔAUC 为 −0.025～−0.030，区间全部跨 0。",
    }
    # 论文 4.4 的取舍：只有这两项通过前后半季稳定性检验，其余不构成结论
    stable_tactics = ["Cut", "Pick & Roll Ball Handler"]

    # --- 组装 ---
    teams_payload = {}
    for t in teams:
        prof = team_share.loc[t]
        teams_payload[t] = {
            "style": str(team_style[t]),
            "style_strength": float(style_strength[t]),
            "style_second": float(style_second[t]),
            "win_rate": float(win_rate[t]),
            "wins": int(wins_n[t]),
            "games": int(games_n[t]),
            "avg_margin": float(margin[t]),
            "profile": {k: float(v) for k, v in prof.items()},
            "percentile": {k: float(pct_rank(team_share[k])[t]) for k in TACTICS},
            "zone_mix": zone_mix[t],
            "family_share": {k: float(fam.loc[t, ("share", k)]) for k in ["挡拆驱动", "转换单打", "无球联动"]},
            "family_z": {k: float(famz.loc[t, k]) for k in ["挡拆驱动", "转换单打", "无球联动"]},
            "splits": splits[t],
        }

    styles_payload = []
    for name in styles:
        members = [t for t in teams if team_style[t] == name]
        cent = team_share.loc[members].mean()
        dev = cent - league_share
        top = dev.sort_values(ascending=False).head(3)
        styles_payload.append(
            {
                "name": name,
                "desc": STYLE_DESC.get(name, "按球队赛季战术画像聚类得到的描述性风格。"),
                "teams": members,
                "key_tactics": [k for k in top.index],
                "mean_share": {k: float(v) for k, v in cent.items()},
                "deviation_pp": {k: float(v) for k, v in dev.items()},
            }
        )

    # --- RQ3 模型层证据：拟合、WAIC、PPC、OOS、前后半季稳定性、识别规格 ---
    rq3: dict[str, object] = {
        "p_cut": float(coef_map.get("Cut", {}).get("p_pos", 1.0)),
        "p_pnr": float(coef_map.get("Pick & Roll Ball Handler", {}).get("p_pos", 0.0)),
        "zone_sig_n": int(sum(bool(v) for t in zone_sig.values() for v in t.values())),
        "zone_n": int(sum(len(t) for t in zone_sig.values())),
    }
    if mainrun:
        # notebook 主运行：与论文 4.3.5 / 表 A7 的 notebook 行同源
        for k in ("r2_share", "r2_share_lo", "r2_share_hi", "resid_share",
                  "r2_full", "r2_full_lo", "r2_full_hi", "resid_full",
                  "waic_share", "waic_full", "dwaic",
                  "ppc_mean_p", "ppc_sd_p",
                  "oos_r2", "oos_rmse", "oos_cover", "oos_n",
                  "half_consistent", "half_total",
                  "zone_sig_n", "zone_n"):
            if k in mainrun:
                rq3[k] = mainrun[k]
        rq3["dr2"] = float(mainrun["r2_full"]) - float(mainrun["r2_share"])
        rq3["run"] = mainrun.get("run", "notebook")
        rq3["run_generated_at"] = mainrun.get("generated_at", "")
    else:
        if fit is not None and "模型" in fit.columns:
            m1 = fit[fit["模型"].str.startswith("m1")]
            m4 = fit[fit["模型"].str.startswith("m4 ")]
            if len(m1):
                rq3["r2_m1"] = float(m1.iloc[0]["R2_均值"])
            if len(m4):
                rq3["r2_m4"] = float(m4.iloc[0]["R2_均值"])
                rq3["dr2_m4"] = float(m4.iloc[0]["ΔR2_相对m1"])
        if waic is not None and "模型" in waic.columns:
            w = waic.set_index("模型")
            for key, name in [("waic_m1", "m1 占比"), ("waic_mix", "m2 占比+位置")]:
                if name in w.index:
                    rq3[key] = float(w.loc[name, "WAIC"])
            if "waic_m1" in rq3 and "waic_mix" in rq3:
                rq3["dwaic"] = float(rq3["waic_mix"]) - float(rq3["waic_m1"])
        if oos is not None and len(oos):
            r = oos.iloc[0]
            for key, col in [("oos_r2", "R2"), ("oos_rmse", "RMSE"), ("oos_cover", "95%覆盖率")]:
                if col in oos.columns:
                    rq3[key] = float(r[col])
        if stab is not None and "方向一致" in stab.columns:
            rq3["half_consistent"] = int(stab["方向一致"].sum())
            rq3["half_total"] = int(len(stab))
    if ppc is not None and "统计量" in ppc.columns and "ppc_mean_p" not in rq3:
        p = ppc.set_index("统计量")
        for key, name in [("ppc_mean_p", "均值"), ("ppc_sd_p", "SD")]:
            if name in p.index:
                rq3[key] = float(p.loc[name, "p_Bayes"])
    if spec is not None and "空切_对比" in spec.columns:
        rq3["spec_cut"] = [float(spec["空切_2.5%"].min()), float(spec["空切_97.5%"].max())]
        rq3["spec_pnr"] = [float(spec["挡拆持球人_2.5%"].min()), float(spec["挡拆持球人_97.5%"].max())]

    src_paths = [
        RQ1 / "06_cluster_labels.csv",
        RQ3 / "00_team_game_matrix.csv",
        coef_path,
        zone_path,
        RQ3 / "44_mainrun_summary.json",   # notebook 主运行（优先）
        RQ3 / "35_bayes_mix_waic.csv",
        RQ3 / "40_transfer_metrics.csv",
        RQ3 / "41_coef_drift.csv",
        RQ3 / "29_ppc_summary.csv",
        RQ3 / "26_spec_comparison.csv",
        RQ3 / "32_bayes_t_coefficients.csv",
    ]
    sync_files = {
        p.relative_to(BASE).as_posix(): {"sha256": _sha256(p), "mtime": _stamp(p)}
        for p in src_paths if p.exists()
    }
    rq3_ran_at = max((v["mtime"] for v in sync_files.values()), default="")

    payload = {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "season": "CBA 2025–26 常规赛",
            "games": int(labels["game_id"].nunique()),
            "team_games": int(len(labels)),
            "teams": len(teams),
            "date_cutoff": cutoff.strftime("%Y-%m-%d"),
            "style_method": "球队赛季平均 10 类占比 → 三族（挡拆/转换单打/无球）份额 → 跨队 z 分数 → 取最高一族为主导风格",
            "sources": {
                "team_profile": "RQ1_无监督聚类/06_cluster_labels.csv",
                "margin_and_zone": "RQ3_队内比较/00_team_game_matrix.csv",
                "coefficients": "RQ3_队内比较/20_bayes_coefficients.csv",
                "zone_effect": "RQ3_队内比较/27b_bayes_zone_centered.csv",
                "stability": "RQ3_队内比较/41_coef_drift.csv",
                "mainrun": "RQ3_队内比较/44_mainrun_summary.json",
                "waic": "RQ3_队内比较/35_bayes_mix_waic.csv",
                "ppc": "RQ3_队内比较/29_ppc_summary.csv",
                "oos": "RQ3_队内比较/40_transfer_metrics.csv",
                "spec": "RQ3_队内比较/26_spec_comparison.csv",
                "robust_t": "RQ3_队内比较/32_bayes_t_coefficients.csv",
            },
            "sync": {"rq3_ran_at": rq3_ran_at, "files": sync_files},
            "rq3": rq3,
        },
        "tactics": [
            {"key": t, "name": TACTIC_CN[t], "short": TACTIC_SHORT[t]} for t in TACTICS
        ],
        "zones": [{"key": z, "name": ZONE_CN[z]} for z in ZONES],
        "league_share": {k: float(v) for k, v in league_share.items()},
        "teams": teams_payload,
        "styles": styles_payload,
        "matchup": matchup,
        "coef": coef_map,
        "zone_effect": zone_map,
        "zone_sig": zone_sig,
        "zone_cells": zone_cells,
        "stable_tactics": stable_tactics,
        "rq2": rq2,
        "monthly": monthly,
        "league_monthly": league_monthly,
        "league_splits": league_splits,
    }

    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    for s in styles_payload:
        print(f"  {s['name']:<6} n={len(s['teams'])}  {', '.join(s['teams'])}")


if __name__ == "__main__":
    main()
