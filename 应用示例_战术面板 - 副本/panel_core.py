# -*- coding: utf-8 -*-
"""应用示例：战术面板 v2（对齐 RQ2 / RQ3 最终结论）。

设计约束
--------
1. 数据是「球队—场次」级：没有 Q1–Q4、没有赛中比分。因此面板只切**主客场**与**前半季/后半季**，
   不再编造节次与剩余时间。
2. 卡片只落在论文站得住的结论上：战术层用空切（+1.77）与挡拆持球（−1.09）两项；
   位置层只认 6 个 CrI 不含 0 的格子；RQ2 的“赛前无增量”写成边界，不进任何计算。
3. 每张卡都带样本量、区间与“关联非因果”；面框单打、无球掩护、二次进攻不作为处方。
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

VENUES = [("all", "全部"), ("home", "主场"), ("away", "客场")]
HALVES = [("all", "全季"), ("h1", "前半季"), ("h2", "后半季")]
KIND_DESC = {
    "up": "这一场该把更多回合交给哪一类进攻",
    "down": "哪一类进攻正在拖后腿，是少打还是改造",
    "zone": "同一个战术，最后在篮下/中距/三分哪个区域终结更值",
    "match": "对面这种打法，历史上怎么打（只做预案，不做预测）",
}
ZONE_CN = {"basket": "篮下", "mid": "中距", "three": "三分"}
ZONE_ORDER = ["basket", "mid", "three"]
STABLE_POS = "Cut"
STABLE_NEG = "Pick & Roll Ball Handler"

CSS = """
<style>
  :root{
    --bg:#0a0f17; --panel:#111a26; --panel2:#0e1722; --line:#22303f;
    --ink:#e9f0fa; --muted:#8fa3bd; --dim:#63788f;
    --teal:#3ddc97; --red:#ff6b7d; --gold:#ffc857; --blue:#5aa9ff; --accent:#ff8a4c;
  }
  .stApp{background:var(--bg);}
  .block-container{padding-top:1rem;padding-bottom:2rem;padding-left:1.2rem;padding-right:1.2rem;max-width:1400px;}
  .tp, .tp *{box-sizing:border-box;}
  .tp{color:var(--ink);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif;
      max-width:1240px;margin:0 auto;}
  .tp a{color:var(--blue);}

  .tp-hero{border:1px solid var(--line);border-radius:14px;
    background:linear-gradient(180deg,#101a26,#0b1219);padding:16px 20px 14px;}
  .tp-hero-top{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;
    padding-bottom:12px;border-bottom:1px solid var(--line);}
  .tp-title{display:flex;align-items:center;gap:10px;flex-wrap:wrap;}
  .tp-mark{width:6px;height:20px;border-radius:2px;background:var(--accent);}
  .tp-hero h1{margin:0;font-size:28px;letter-spacing:.6px;}
  .tp-season{color:var(--muted);font-size:12.5px;letter-spacing:.3px;}
  .tp-hero-meta{display:flex;align-items:center;gap:10px;flex-wrap:wrap;}
  .tp-tag{font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid #33465c;color:#b9cbe4;}
  .tp-snap{font-size:10.5px;color:var(--dim);}

  .tp-hero-vs{display:grid;grid-template-columns:1fr 52px 1fr;grid-template-rows:auto auto;
    gap:5px 10px;align-items:center;margin-top:14px;}
  .tp-hname{grid-column:1;grid-row:1;font-size:24px;font-weight:700;letter-spacing:.4px;}
  .tp-hname.r{grid-column:3;grid-row:1;text-align:right;}
  .tp-hstyle{grid-column:1;grid-row:2;justify-self:start;font-size:12.5px;padding:3px 10px;border-radius:999px;
    border:1px solid #33465c;color:var(--muted);}
  .tp-hstyle.r{grid-column:3;grid-row:2;justify-self:end;}
  .tp-hmid{grid-column:2;grid-row:1/span 2;text-align:center;color:var(--dim);font-size:12px;letter-spacing:1px;}

  .tp-sec{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin:24px 0 10px;}
  .tp-sec h2{font-size:23px;margin:0;letter-spacing:.6px;}
  .tp-sec .hint{color:var(--dim);font-size:11.5px;}

  .tp-chart{border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:12px 14px;}
  .tp-chart h3{margin:0 0 3px;font-size:17px;font-weight:700;letter-spacing:.2px;}
  .tp-chart .ch{color:var(--dim);font-size:11.5px;margin-bottom:8px;line-height:1.6;}
  .tp-chart svg, .tp-court svg{display:block;width:100%;height:auto;}
  .tp-2{display:grid;grid-template-columns:1fr 1fr;gap:10px;}
  .tp-2b{display:grid;grid-template-columns:1.05fr .95fr;gap:10px;}
  .tp-stack{display:grid;gap:10px;}

  .tp-courts{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
  .tp-court{border:1px solid var(--line);border-radius:10px;padding:8px 8px 2px;background:#0b1420;}
  .tp-court.on{border-color:var(--gold);}
  .tp-court-t{display:flex;justify-content:space-between;align-items:baseline;font-size:12px;color:#c3d2e6;margin-bottom:2px;}
  .tp-court-t span{color:var(--muted);font-size:10.5px;}
  .tp-zone-legend{color:var(--dim);font-size:9.5px;margin-top:6px;line-height:1.6;}

  .tp-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;}
  .tp-card{position:relative;display:flex;flex-direction:column;color:var(--ink);border:1px solid var(--line);
    border-radius:14px;background:linear-gradient(180deg,#111a26,#0d151f);
    padding:17px 20px 16px 24px;overflow:hidden;}
  .tp-card:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--dim);}
  .tp-card.up:before{background:var(--teal);}
  .tp-card.down:before{background:var(--red);}
  .tp-card.zone:before{background:var(--gold);}
  .tp-card.match:before{background:var(--blue);}
  .tp-card .top{display:flex;align-items:center;gap:8px;margin-bottom:9px;}
  .tp-num{font-size:11px;font-weight:700;letter-spacing:1.2px;color:var(--dim);}
  .tp-kind{font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid #33465c;color:#b9cbe4;}
  .tp-kind.up{border-color:#21543f;background:#0f2a20;color:#8ee8bd;}
  .tp-kind.down{border-color:#5a2431;background:#2a1219;color:#ffb0ba;}
  .tp-kind.zone{border-color:#5a4a20;background:#2a2410;color:#ffd98a;}
  .tp-kind.match{border-color:#27415f;background:#0f1c2b;color:#a8cdff;}
  .tp-conf{font-size:11px;margin-left:auto;color:var(--muted);}
  .tp-conf.high{color:var(--teal);}
  .tp-conf.mid{color:var(--gold);}
  .tp-conf.low{color:var(--red);}
  .tp-card h3{margin:0 0 8px;font-size:19px;line-height:1.5;letter-spacing:.2px;color:var(--ink);}
  .tp-action{margin:0;font-size:12.5px;line-height:1.75;color:#cfdcf0;}
  .tp-steps{margin:12px 0 0;padding-left:16px;color:#b9c9dd;font-size:11.5px;line-height:1.65;}
  .tp-steps li{margin-bottom:3px;}
  .tp-basis{margin-top:auto;padding-top:10px;border-top:1px dashed var(--line);
    color:var(--dim);font-size:10.5px;line-height:1.6;}
  .tp-chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:auto;padding-top:14px;}
  .tp-viz{margin:14px 0 0;}
  .tp-viz svg{display:block;width:100%;height:16px;}
  .tp-viz .cap{display:flex;justify-content:space-between;color:var(--muted);font-size:10.5px;margin-top:3px;}
  .tp-chip{font-size:11px;padding:2px 7px;border-radius:6px;background:#0b1420;border:1px solid #24344a;color:#a9bdd8;}
  .tp-chip.up{color:#8ee8bd;border-color:#21543f;}
  .tp-chip.down{color:#ffb0ba;border-color:#5a2431;}
  .tp-why{margin:6px 0 0;padding-left:15px;color:var(--muted);font-size:12px;line-height:1.75;}
  .tp-why li{margin-bottom:3px;}
  .tp-foot{position:relative;margin-top:18px;border-top:1px dashed var(--line);padding-top:14px;
    color:var(--dim);font-size:11.5px;line-height:1.85;}
  .tp-foot p{margin:0 0 4px;}
  .tp-foot b{color:var(--muted);}
  .tp-foot-top{display:flex;align-items:center;gap:8px;margin-bottom:8px;
    color:var(--muted);font-size:12.5px;font-weight:600;}
  .tp-more{position:static;display:inline-block;}
  .tp-more>summary{list-style:none;cursor:pointer;width:18px;height:18px;border-radius:50%;
    border:1px solid var(--line);background:var(--panel2);color:var(--muted);
    display:flex;align-items:center;justify-content:center;font-size:11px;}
  .tp-more>summary::-webkit-details-marker{display:none;}
  .tp-more[open]>summary{color:var(--ink);border-color:#3d5470;}
  .tp-more-body{position:absolute;right:0;bottom:calc(100% + 8px);width:600px;max-width:72vw;z-index:9;
    background:#121c28;border:1px solid #2c3d52;border-radius:12px;padding:14px 16px;
    box-shadow:0 16px 40px rgba(0,0,0,.55);color:var(--muted);font-size:11.5px;
    line-height:1.7;text-align:left;}
  .tp-more-body h4{margin:0 0 4px;font-size:12.5px;color:var(--ink);font-weight:700;}
  .tp-more-body h4:not(:first-child){margin-top:10px;}
  .tp-more-body ul{margin:0;padding-left:16px;}
  .tp-more-body li{margin-bottom:2px;}
  .tp-internal{margin-top:10px;padding-top:8px;border-top:1px dashed var(--line);
    font-size:9.5px;color:#5a6c80;line-height:1.6;}
  @media (max-width:980px){
    .tp-2,.tp-2b,.tp-grid{grid-template-columns:1fr;}
    .tp-hero-vs{grid-template-columns:1fr;}
    .tp-hname,.tp-hname.r,.tp-hstyle,.tp-hstyle.r{grid-column:1;grid-row:auto;text-align:left;justify-self:start;}
    .tp-hmid{display:none;}
  }
</style>
"""


# ---------------------------------------------------------------- data utils

def load_data(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else Path(__file__).parent / "panel_data.json"
    return json.loads(p.read_text(encoding="utf-8"))


def check_sync(data: dict) -> list[str]:
    p = Path(__file__).parent / "panel_data.json"
    return [] if p.exists() else ["panel_data.json 不存在"]


def compact_html(s: str) -> str:
    """压掉标签之间的空白，避免 Streamlit 把缩进当代码块。"""
    return re.sub(r">\s+<", "><", s).strip()


def tactic_name(data: dict, key: str) -> str:
    for t in data["tactics"]:
        if t["key"] == key:
            return t["name"]
    return key


def tactic_short(data: dict, key: str) -> str:
    for t in data["tactics"]:
        if t["key"] == key:
            return t["short"]
    return key


def style_of(data: dict, team: str) -> str:
    return data["teams"][team]["style"]


def matchup(data: dict, my: str, opp: str) -> dict[str, Any] | None:
    return data.get("matchup", {}).get(style_of(data, my), {}).get(style_of(data, opp))


def split_of(data: dict, team: str, venue: str, half: str) -> dict[str, Any]:
    s = data["teams"][team].get("splits", {})
    return (s.get(f"{venue}_{half}") or s.get(f"{venue}_all")
            or s.get("all_all") or s.get("all", {}))


def profile_of(data: dict, team: str, venue: str, half: str) -> dict[str, float]:
    """当前口径下的十类占比；该口径没比赛时退回全季。"""
    rec = split_of(data, team, venue, half)
    if rec.get("games") and rec.get("profile"):
        return rec["profile"]
    return data["teams"][team]["profile"]


def league_profile_of(data: dict, venue: str, half: str) -> dict[str, float]:
    rec = (data.get("league_splits", {}).get(f"{venue}_{half}")
           or data.get("league_splits", {}).get("all_all") or {})
    return rec.get("profile") or data["league_share"]


def zone_mix_of(data: dict, team: str, venue: str, half: str) -> dict[str, dict[str, float]]:
    rec = split_of(data, team, venue, half)
    return rec.get("zone_mix") or data["teams"][team]["zone_mix"]


def percentile_in(data: dict, tactic: str, venue: str, half: str, value: float) -> float:
    """同一口径下，这支队在 20 队里的百分位。"""
    key = f"{venue}_{half}"
    vals = sorted(
        data["teams"][t].get("splits", {}).get(key, {}).get("profile", {}).get(tactic, 0.0)
        for t in data["teams"]
    )
    n = len(vals)
    if n < 2:
        return 50.0
    below = sum(1 for x in vals if x < value - 1e-12)
    equal = sum(1 for x in vals if abs(x - value) <= 1e-12)
    rank = below + (equal + 1) / 2
    return (rank - 0.5) * 100 / (n - 1)


def zone_pick(data: dict, my: str, venue: str = "all", half: str = "all") -> dict[str, Any] | None:
    """最终落位地区卡与半场图共用的选格：本队用量 × 压在该区的比例 × 效益。"""
    prof = profile_of(data, my, venue, half)
    zmix = zone_mix_of(data, my, venue, half)
    cands = []
    for cell in data.get("zone_cells", []):
        if cell["effect"] >= 0:
            continue
        tac, z = cell["tactic"], cell["zone"]
        share = zmix.get(tac, {}).get(z, 0.0)
        cands.append((prof.get(tac, 0.0) * share * abs(cell["effect"]), tac, z))
    if not cands:
        return None
    _, tac, z_worst = max(cands)
    eff = data["zone_effect"][tac]
    z_best = max(ZONE_ORDER, key=lambda z: eff.get(z, 0))
    return {
        "tactic": tac, "best": z_best, "worst": z_worst,
        "contrast": eff[z_best] - eff[z_worst],
        "mix": zmix.get(tac, {}),
    }


def record_text(rec: dict[str, float]) -> str:
    g, w = int(rec.get("games", 0)), int(rec.get("wins", 0))
    return f"{w}–{g - w}" if g else "—"


def margin_text(x: float) -> str:
    return f"{x:+.1f}"


# ---------------------------------------------------------------- svg pieces

def _tac_color(data: dict, key: str) -> str:
    c = data["coef"][key]
    stable = data.get("stable_tactics", [])
    if key in stable:
        return "var(--teal)" if c["per_sd"] > 0 else "var(--red)"
    if c.get("significant"):
        return "var(--gold)"
    return "#41556d"


def svg_profile(data: dict, my: str, venue: str = "all", half: str = "all") -> str:
    """十类战术占比：本队条 + 同口径联盟平均刻度。随球队与主客/半季口径变。"""
    prof = profile_of(data, my, venue, half)
    lgp = league_profile_of(data, venue, half)
    rows = sorted(data["tactics"], key=lambda x: -prof[x["key"]])
    W, H, L, R, T, rh = 560, 348, 118, 524, 34, 30
    share_pct = {x["key"]: prof[x["key"]] * 100 for x in data["tactics"]}
    lg_pct = {k: v * 100 for k, v in lgp.items()}
    vmax = max(max(share_pct.values()), max(lg_pct.values())) * 1.18

    def x(v: float) -> float:
        return L + v / vmax * (R - L)

    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']
    for g in (0, 10, 20):
        gx = x(g)
        out.append(f'<line x1="{gx:.1f}" y1="{T-8}" x2="{gx:.1f}" y2="{H-18}" stroke="#1b2a3a" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{H-5}" fill="#4d6379" font-size="9" text-anchor="middle">{g}%</text>')
    for i, tac in enumerate(rows):
        k = tac["key"]
        y = T + i * rh
        share, lg = share_pct[k], lg_pct[k]
        col = _tac_color(data, k)
        out.append(f'<text x="{L-10}" y="{y+13}" fill="#c3d2e6" font-size="11" text-anchor="end">{html.escape(tac["short"])}</text>')
        out.append(f'<rect x="{L}" y="{y+3}" width="{max(1.5, x(share)-L):.1f}" height="13" rx="3" fill="{col}" opacity="0.9"/>')
        out.append(f'<line x1="{x(lg):.1f}" y1="{y+1}" x2="{x(lg):.1f}" y2="{y+18}" stroke="#e9f0fa" stroke-width="1.4" opacity="0.55"/>')
        tx = max(x(share), x(lg)) + 8
        out.append(f'<text x="{tx:.1f}" y="{y+14}" fill="#9db2c9" font-size="10">{share:.1f}%</text>')
    out.append("</svg>")
    return "".join(out)


def svg_forest(data: dict) -> str:
    """十项战术的 δ* 与 95% CrI；稳定项高亮。"""
    rows = sorted(data["tactics"], key=lambda x: -data["coef"][x["key"]]["per_sd"])
    W, H, L, R, T, rh = 560, 348, 118, 500, 36, 30
    vmin, vmax = -2.2, 2.6

    def x(v: float) -> float:
        return L + (v - vmin) / (vmax - vmin) * (R - L)

    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']
    out.append(f'<line x1="{x(0):.1f}" y1="{T-10}" x2="{x(0):.1f}" y2="{H-16}" stroke="#3a4f69" stroke-width="1" stroke-dasharray="3 3"/>')
    for g in (-2, -1, 1, 2):
        out.append(f'<line x1="{x(g):.1f}" y1="{T-8}" x2="{x(g):.1f}" y2="{H-16}" stroke="#16222f" stroke-width="1"/>')
        out.append(f'<text x="{x(g):.1f}" y="{H-4}" fill="#4d6379" font-size="9" text-anchor="middle">{g:+d}</text>')
    for i, tac in enumerate(rows):
        k = tac["key"]
        c = data["coef"][k]
        y = T + i * rh + 8
        col = _tac_color(data, k)
        out.append(f'<text x="{L-10}" y="{y+4}" fill="#c3d2e6" font-size="11" text-anchor="end">{html.escape(tac["short"])}</text>')
        out.append(f'<line x1="{x(c["ci_lo_sd"]):.1f}" y1="{y}" x2="{x(c["ci_hi_sd"]):.1f}" y2="{y}" stroke="{col}" stroke-width="2" opacity="0.55"/>')
        out.append(f'<circle cx="{x(c["per_sd"]):.1f}" cy="{y}" r="3.6" fill="{col}"/>')
        out.append(f'<text x="{x(c["ci_hi_sd"])+8:.1f}" y="{y+4}" fill="#8fa3bd" font-size="9.5">{c["per_sd"]:+.2f}</text>')
    out.append("</svg>")
    return "".join(out)


def court_svg(data: dict, tac: str, my: str, venue: str, half: str) -> str:
    """单个战术的半场示意：三区按效应上色，标出效应值与本队该区占比。"""
    eff = data["zone_effect"].get(tac, {})
    sig = data["zone_sig"].get(tac, {})
    mix = zone_mix_of(data, my, venue, half).get(tac, {})
    W, H = 232, 206
    uid = "ct" + re.sub(r"[^A-Za-z]", "", tac)
    best = max(ZONE_ORDER, key=lambda z: eff.get(z, 0))
    worst = min(ZONE_ORDER, key=lambda z: eff.get(z, 0))
    best_sig = bool(sig.get(best, False))

    def col(z: str) -> str:
        if not sig.get(z):
            return "#22303f"
        return "var(--teal)" if eff.get(z, 0) > 0 else "var(--red)"

    def op(z: str) -> float:
        if not sig.get(z):
            return 0.55
        v = abs(eff.get(z, 0))
        return min(0.55, 0.26 + v / 1.6 * 0.32)

    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']
    out.append(f'<defs><clipPath id="{uid}"><rect x="8" y="6" width="216" height="190" rx="8"/></clipPath>'
               f'<marker id="ah{uid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" '
               f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#ffc857"/></marker></defs>')
    out.append('<rect x="8" y="6" width="216" height="190" rx="8" fill="#0c141e" stroke="#22303f" stroke-width="1.4"/>')
    out.append(f'<g clip-path="url(#{uid})">')
    three_area = ('M8,6 H224 V196 H8 Z '
                  'M116,168 m-84,0 a84,84 0 1,0 168,0 a84,84 0 1,0 -168,0')
    out.append(f'<path d="{three_area}" fill-rule="evenodd" fill="{col("three")}" opacity="{op("three"):.2f}"/>')
    out.append(f'<circle cx="116" cy="168" r="84" fill="{col("mid")}" opacity="{op("mid"):.2f}"/>')
    out.append(f'<rect x="80" y="104" width="72" height="92" fill="{col("basket")}" opacity="{op("basket"):.2f}"/>')
    out.append('<circle cx="116" cy="168" r="84" fill="none" stroke="#3a4f69" stroke-width="1" stroke-dasharray="4 3"/>')
    out.append('<rect x="80" y="104" width="72" height="92" fill="none" stroke="#3a4f69" stroke-width="1"/>')
    out.append('<circle cx="116" cy="104" r="26" fill="none" stroke="#3a4f69" stroke-width="1" stroke-dasharray="3 3"/>')
    out.append('<circle cx="116" cy="172" r="4" fill="#ff8a4c"/>')
    out.append('<line x1="98" y1="180" x2="134" y2="180" stroke="#e9f0fa" stroke-width="1.6" opacity="0.6"/>')
    out.append("</g>")
    out.append('<rect x="8" y="6" width="216" height="190" rx="8" fill="none" stroke="#22303f" stroke-width="1.4"/>')

    def label(z: str, x: float, y: float, anchor: str = "start") -> str:
        v = eff.get(z, 0)
        s = mix.get(z, 0) * 100
        strong = bool(sig.get(z))
        c = "#e9f0fa" if strong else "#7f93aa"
        fw = "700" if strong else "400"
        return (f'<text x="{x}" y="{y}" fill="{c}" font-size="10.5" font-weight="{fw}" text-anchor="{anchor}">'
                f'{ZONE_CN[z]} {v:+.2f}</text>'
                f'<text x="{x}" y="{y+11}" fill="#8fa3bd" font-size="8.5" text-anchor="{anchor}">本队 {s:.0f}%</text>')

    out.append(label("three", 16, 30))
    out.append(label("mid", 34, 172))
    out.append(label("basket", 116, 118, "middle"))

    anchors = {"three": (64, 46), "mid": (40, 142), "basket": (104, 162)}
    if best_sig:
        x1, y1 = anchors[worst]
        x2, y2 = anchors[best]
        cx, cy = min(x1, x2) - 16, (y1 + y2) / 2
        out.append(f'<path d="M{x1},{y1} Q{cx:.1f},{cy:.1f} {x2},{y2}" fill="none" stroke="#ffc857" '
                   f'stroke-width="2.6" stroke-linecap="round" marker-end="url(#ah{uid})" opacity="0.95"/>')
    else:
        x1, y1 = anchors[worst]
        out.append(f'<circle cx="{x1}" cy="{y1}" r="11" fill="none" stroke="var(--red)" stroke-width="2" opacity="0.9"/>')
        out.append(f'<line x1="{x1 - 7}" y1="{y1 + 7}" x2="{x1 + 7}" y2="{y1 - 7}" stroke="var(--red)" stroke-width="2" opacity="0.9"/>')
    out.append("</svg>")
    return "".join(out)


def zone_board(data: dict, my: str, venue: str = "all", half: str = "all") -> str:
    """四个战术的半场示意：只收有显著格的战术。"""
    tacs = [t["key"] for t in data["tactics"]
            if any(data["zone_sig"].get(t["key"], {}).values())]
    pick = zone_pick(data, my, venue, half)
    cards = []
    for tac in tacs:
        name = tactic_short(data, tac)
        share = profile_of(data, my, venue, half).get(tac, 0) * 100
        marked = bool(pick and pick["tactic"] == tac)
        cards.append(
            f'<div class="tp-court{" on" if marked else ""}">'
            f'<div class="tp-court-t">{html.escape(name)}<span>本队 {share:.0f}%</span></div>'
            f'{court_svg(data, tac, my, venue, half)}</div>'
        )
    return (f'<div class="tp-courts">{"".join(cards)}</div>'
            f'<div class="tp-zone-legend">金箭头＝建议把出手往这个方向挪；红叉＝这一区偏负、能减就减；'
            f'灰色区＝区间跨 0，不解读。金框＝最终落位地区卡选中的战术。</div>')


def svg_matchup(data: dict, my: str) -> str:
    """风格对位矩阵（3×3）：胜率 + 场次，突出本队所在行。"""
    styles = [s["name"] for s in data["styles"]]
    W, H, L, T, cw, ch = 440, 236, 92, 44, 112, 52
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']
    my_style = style_of(data, my)
    for j, s in enumerate(styles):
        out.append(f'<text x="{L+j*cw+cw/2}" y="{T-12}" fill="#8fa3bd" font-size="10" text-anchor="middle">{html.escape(s)}</text>')
    for i, rs in enumerate(styles):
        y = T + i * ch
        hi = rs == my_style
        out.append(f'<text x="{L-8}" y="{y+ch/2+4}" fill="{"#e9f0fa" if hi else "#9db2c9"}" font-size="10.5" text-anchor="end">{html.escape(rs)}</text>')
        for j, cs in enumerate(styles):
            x0 = L + j * cw
            rec = data["matchup"].get(rs, {}).get(cs)
            if not rec or not rec.get("games"):
                out.append(f'<rect x="{x0+3}" y="{y+3}" width="{cw-6}" height="{ch-6}" rx="5" fill="#0d1622" stroke="#1b2a3a"/>')
                out.append(f'<text x="{x0+cw/2}" y="{y+ch/2+4}" fill="#3c4f63" font-size="10" text-anchor="middle">—</text>')
                continue
            wr = rec["win_rate"]
            col = "var(--teal)" if wr >= 0.55 else ("var(--red)" if wr <= 0.45 else "var(--gold)")
            op = 0.10 + (abs(wr - 0.5) / 0.5) * 0.22
            border = "#5a7ea8" if hi else "#22303f"
            out.append(f'<rect x="{x0+3}" y="{y+3}" width="{cw-6}" height="{ch-6}" rx="5" fill="{col}" opacity="{op:.2f}" stroke="{border}" stroke-width="{1.6 if hi else 1}"/>')
            out.append(f'<text x="{x0+cw/2}" y="{y+ch/2-2}" fill="#e9f0fa" font-size="13" font-weight="600" text-anchor="middle">{wr*100:.0f}%</text>')
            out.append(f'<text x="{x0+cw/2}" y="{y+ch/2+14}" fill="#8fa3bd" font-size="9" text-anchor="middle">n={rec["games"]}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_trend(data: dict, my: str) -> str:
    """月度场均净胜分（本队）。"""
    ms = data.get("monthly", {}).get(my, [])
    ms = [m for m in ms if m["games"] >= 5]
    W, H, L, R, T, B = 440, 178, 40, 414, 26, 146
    lim = max(15.0, max((abs(m["avg_margin"]) for m in ms), default=0) + 3)
    lo, hi = -lim, lim

    def y(v: float) -> float:
        return T + (hi - v) / (hi - lo) * (B - T)

    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']
    out.append(f'<line x1="{L}" y1="{y(0):.1f}" x2="{R}" y2="{y(0):.1f}" stroke="#2b3d52" stroke-width="1"/>')
    out.append(f'<text x="{L-6}" y="{y(0)+3:.1f}" fill="#4d6379" font-size="9" text-anchor="end">0</text>')
    if not ms:
        out.append("</svg>")
        return "".join(out)
    step = (R - L) / max(1, len(ms) - 1)
    pts = [(L + i * step, y(m["avg_margin"])) for i, m in enumerate(ms)]
    path = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    out.append(f'<polyline points="{path}" fill="none" stroke="var(--blue)" stroke-width="2.2" stroke-linejoin="round"/>')
    for (px, py), m in zip(pts, ms):
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="var(--blue)"/>')
        ty = max(T + 8, py - 9)
        out.append(f'<text x="{px:.1f}" y="{ty:.1f}" fill="#a8cdff" font-size="9" text-anchor="middle">{m["avg_margin"]:+.0f}</text>')
        out.append(f'<text x="{px:.1f}" y="{B+14}" fill="#54697f" font-size="9" text-anchor="middle">{m["month"][2:]}</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- cards

def _card(kind: str, label: str, title: str, advice: str, steps: list[str],
          basis: str, conf: str, viz: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"kind": kind, "kind_label": label, "kind_desc": KIND_DESC.get(kind, ""),
            "title": title, "advice": advice, "steps": steps, "basis": basis,
            "conf": conf, "viz": viz}


def _viz_html(v: dict[str, Any] | None) -> str:
    """卡片里的小图：用量条 / 三区分段 / 胜率条。"""
    if not v:
        return ""
    W, H = 260, 16
    if v["type"] == "share":
        vmax = max(v["league"] * 1.9, v["value"] * 1.35, 8.0)

        def x(t: float) -> float:
            return 2 + t / vmax * (W - 4)

        bar = (f'<rect x="2" y="5" width="{W-4}" height="7" rx="3.5" fill="#0b1420"/>'
               f'<rect x="2" y="5" width="{max(2.0, x(v["value"]) - 2):.1f}" height="7" rx="3.5" fill="{v["color"]}" opacity="0.85"/>'
               f'<line x1="{x(v["league"]):.1f}" y1="2" x2="{x(v["league"]):.1f}" y2="15" stroke="#e9f0fa" stroke-width="1.4" opacity="0.75"/>')
        cap = (f'<span>本队 {v["value"]:.1f}%</span>'
               f'<span>联盟 {v["league"]:.1f}%</span>')
    elif v["type"] == "seg":
        total = sum(s for _, s, _ in v["segs"]) or 1.0
        px, parts = 2.0, []
        for _, s, e in v["segs"]:
            w = (s / total) * (W - 4)
            col = "var(--teal)" if e > 0 else "var(--red)"
            op = "0.85" if abs(e) >= 0.4 else "0.35"
            parts.append(f'<rect x="{px:.1f}" y="5" width="{max(0.0, w):.1f}" height="7" fill="{col}" opacity="{op}"/>')
            px += w
        bar = "".join(parts)
        cap = "".join(f'<span>{n} {s:.0f}%</span>' for n, s, _ in v["segs"])
    else:  # rate
        px = 2 + v["value"] / 100 * (W - 4)
        bar = (f'<rect x="2" y="5" width="{W-4}" height="7" rx="3.5" fill="#0b1420"/>'
               f'<rect x="2" y="5" width="{max(2.0, px - 2):.1f}" height="7" rx="3.5" fill="#5aa9ff" opacity="0.85"/>'
               f'<line x1="{2 + 0.5 * (W - 4):.1f}" y1="2" x2="{2 + 0.5 * (W - 4):.1f}" y2="15" stroke="#e9f0fa" stroke-width="1.4" opacity="0.7"/>')
        cap = f'<span>胜率 {v["value"]:.0f}%</span><span>五成线</span>'
    return (f'<div class="tp-viz"><svg viewBox="0 0 {W} {H}" preserveAspectRatio="none">{bar}</svg>'
            f'<div class="cap">{cap}</div></div>')


def _delta_word(x: float) -> str:
    if abs(x) < 0.05:
        return "基本持平"
    return f"多 {x:.2f} 分" if x > 0 else f"少 {abs(x):.2f} 分"


def build_cards(data: dict, my: str, opp: str, venue: str = "all", half: str = "all") -> list[dict[str, Any]]:
    """4 张卡：标题 / 建议 / 具体做法 / 数据依据 / 置信度。

    卡片只讲“做什么、做多少”，量化的依据压成一行小字放在卡片底部。
    """
    me = data["teams"][my]
    prof = profile_of(data, my, venue, half)
    lgp = league_profile_of(data, venue, half)
    vlabel = dict(VENUES).get(venue, "全部")
    hlabel = dict(HALVES).get(half, "全季")
    scope = f"{vlabel}/{hlabel}"
    cards: list[dict[str, Any]] = []

    # ---- C1 主要进攻方向：空切 ----
    k = STABLE_POS
    c = data["coef"][k]
    share = prof[k] * 100
    pct = percentile_in(data, k, venue, half, prof[k])
    lg_share = lgp[k] * 100
    target = share + 2
    basis = f"空切用量每高一个标准差，场均约 +{c['per_sd']:.2f} 分；本队用量排联盟约 P{pct:.0f}。"
    if pct >= 75:
        head = "空切已经打得多，保持即可"
        advice = f"本口径下，你们空切占 {share:.1f}%，在联盟 20 队里属于偏多（前 25% 左右）。数量不用再加。"
        steps = [
            "空切回合数量保持，不再硬加战术；",
            "重点看空切后的最终落位和终结质量，参考「最终落位区域」卡；",
            "如果空切后经常变成低效终结，优先改落点，不是加次数。",
        ]
        conf = "高"
    elif pct >= 40:
        head = "空切可再加一点，先小步走"
        advice = (f"本口径你们空切占 {share:.1f}%，联盟平均 {lg_share:.1f}%，属于中游。"
                  f"建议先往 {target:.0f}% 走。")
        steps = [
            "每场先固定加 2–3 个弱侧切入 / 背切；",
            "优先在强侧持球吸引防守后触发：弱侧 45 度背切、底角反跑；",
            "先让无球端多动起来，再看空切后的终结效率。",
        ]
        conf = "高"
    else:
        head = "空切明显偏少，可弥补"
        advice = (f"本口径你们空切只有 {share:.1f}%，比联盟平均低 {lg_share - share:.1f} 个百分点，"
                  f"属于偏少。建议先往 {target:.0f}% 走。")
        steps = [
            "每节至少安排 1–2 次底线穿插或弱侧背切；",
            "先加最简单的无球动作：底线反跑、弱侧 45 度背切、底角上提后反切；",
            "先把空切次数补到联盟中游。",
        ]
        conf = "高"
    cards.append(_card(
        "up", f"主要进攻方向 · {tactic_name(data, k)}", head, advice, steps, basis, conf,
        viz={"type": "share", "value": share, "league": lg_share, "color": "var(--teal)"},
    ))

    # ---- C2 避免进攻方向：挡拆持球 ----
    k = STABLE_NEG
    c = data["coef"][k]
    share = prof[k] * 100
    pct = percentile_in(data, k, venue, half, prof[k])
    lg_share = lgp[k] * 100
    basis = (f"挡拆持球用量每高一个标准差，效应约 {c['per_sd']:.2f} 分；"
             f"本队用量排联盟约 P{pct:.0f}。")
    if pct >= 75:
        head = "挡拆持球是骨架，改短不改少"
        advice = (f"在{scope}下，你们挡拆持球占 {share:.1f}%，在联盟 20 队里属于偏多"
                  f"（第 {pct:.0f} 百分位，约前 25%）。数量别再往上加；它是骨架，"
                  f"但要改短时进攻、改早出球。")
        steps = [
            "改成短挡拆、早顺下，少让持球人停球硬解；",
            "落后时别把它当成唯一追分手段，留一些无球切入和转换回合；",
            "优先改“短挡拆 + 早出球”。",
        ]
        conf = "中"
    else:
        head = "挡拆持球别再往上加"
        advice = (f"在{scope}下，你们挡拆持球占 {share:.1f}%，联盟平均 {lg_share:.1f}%，"
                  f"还没到偏多档。建议保持现有比例。")
        steps = [
            "避免落后时把回合全堆给持球挡拆；",
            "优先用早攻、无球切入和转换补回合；",
            "若持球挡拆效率低，先缩短持球时间、增加早顺下，不靠加量解决。",
        ]
        conf = "中"
    cards.append(_card(
        "down", f"避免进攻方向 · {tactic_name(data, k)}", head, advice, steps, basis, conf,
        viz={"type": "share", "value": share, "league": lg_share, "color": "var(--red)"},
    ))

    # ---- C3 最终落位区域 ----
    pick = zone_pick(data, my, venue, half)
    if pick:
        tac, z_best, z_worst = pick["tactic"], pick["best"], pick["worst"]
        eff = data["zone_effect"][tac]
        mix = pick["mix"]
        name = tactic_name(data, tac)
        contrast = pick["contrast"]
        best_sig = bool(data["zone_sig"].get(tac, {}).get(z_best, False))
        if best_sig:
            head = f"「{name}」多打{ZONE_CN[z_best]}，少停{ZONE_CN[z_worst]}"
            advice = (f"在{scope}下，这项战术有 {mix[z_worst] * 100:.0f}% 落在{ZONE_CN[z_worst]}、"
                      f"{mix[z_best] * 100:.0f}% 落在{ZONE_CN[z_best]}。把{ZONE_CN[z_worst]}那部分往"
                      f"{ZONE_CN[z_best]}挪，哪怕只挪三分之一，也是这项最直接的收益。")
            basis = (f"{ZONE_CN[z_best]} {eff[z_best]:+.2f} 分、{ZONE_CN[z_worst]} {eff[z_worst]:+.2f} 分"
                     f"（相对该战术三区平均）；本队 {ZONE_CN[z_best]} 占 {mix[z_best] * 100:.0f}%、"
                     f"{ZONE_CN[z_worst]} 占 {mix[z_worst] * 100:.0f}%。")
        else:
            head = f"「{name}」少在{ZONE_CN[z_worst]}停球"
            advice = (f"本口径这项战术有 {mix[z_worst] * 100:.0f}% 落在{ZONE_CN[z_worst]}，"
                      f"这一格有明确负向证据（区间不含 0）。{ZONE_CN[z_best]}那边没有显著证据，"
                      f"所以只做一件事：{ZONE_CN[z_worst]}出手 / 停球能减就减，不强行改到某个「好区」。")
            basis = (f"{ZONE_CN[z_worst]} {eff[z_worst]:+.2f} 分（相对该战术三区平均，区间不含 0）；"
                     f"本队 {ZONE_CN[z_worst]} 占 {mix[z_worst] * 100:.0f}%；"
                     f"{ZONE_CN[z_best]} 没有显著证据。")
        cards.append(_card(
            "zone", f"最终落位区域 · {name}", head, advice, [], basis,
            "中" if best_sig and contrast >= 1.5 else "低",
            viz={"type": "seg", "segs": [(ZONE_CN[z], mix.get(z, 0) * 100, eff.get(z, 0)) for z in ZONE_ORDER]},
        ))

    # ---- C4 对手风格 ----
    m = matchup(data, my, opp)
    if m and m.get("games"):
        wr = m["win_rate"]
        if wr >= 0.55:
            head = "相对对手占优，预案照打"
            tail = "相对占优。但这不是“必胜预测”。"
        elif wr <= 0.45:
            head = "相对对手吃亏，预案参考改节奏"
            tail = "相对吃亏。预案可以参考，但需要改节奏。"
        else:
            head = "五五开，可先试探"
            tail = "基本五五开。预案先试探，不要过度准备。"
        advice = (f"历史上你们这种风格打对方这种风格，{m['games']} 场里赢了 {m['wins']} 场"
                  f"（{wr * 100:.0f}%），{tail}")
        basis = (f"历史交锋 {m['games']} 场，{m['wins']} 胜，胜率 {wr * 100:.1f}%；"
                 f"用途=预案，并非预测。")
        cards.append(_card(
            "match", "对手风格 · 对位预案", head, advice, [], basis,
            "中" if m["games"] >= 60 else "低",
            viz={"type": "rate", "value": wr * 100},
        ))
    return cards


def cards_html(cards: list[dict[str, Any]]) -> str:
    out = []
    for i, c in enumerate(cards, 1):
        conf_cls = {"高": "high", "中": "mid", "低": "low"}.get(c["conf"], "")
        steps = "".join(f"<li>{html.escape(x)}</li>" for x in (c.get("steps") or []))
        steps_html = f'<ol class="tp-steps">{steps}</ol>' if steps else ""
        out.append(
            f'<div class="tp-card {c["kind"]}">'
            f'<div class="top"><span class="tp-num">{i:02d}</span>'
            f'<span class="tp-kind {c["kind"]}">{html.escape(c["kind_label"])}</span>'
            f'<span class="tp-conf {conf_cls}">置信度 {html.escape(c["conf"])}</span></div>'
            f'<h3>{html.escape(c["title"])}</h3>'
            f'<p class="tp-action">{html.escape(c["advice"])}</p>'
            f'{_viz_html(c.get("viz"))}'
            f'{steps_html}'
            f'<div class="tp-basis">数据依据：{html.escape(c["basis"])}</div>'
            f'</div>'
        )
    return f'<div class="tp-grid">{"".join(out)}</div>'


# ---------------------------------------------------------------- page

def _kpi(label: str, value: str, sub: str) -> str:
    return (f'<div class="tp-kpi"><div class="k">{html.escape(label)}</div>'
            f'<div class="v">{html.escape(value)}</div><div class="s">{html.escape(sub)}</div></div>')


def render_body(data: dict, my: str, opp: str, venue: str = "all", half: str = "all") -> str:
    vlabel = dict(VENUES).get(venue, "全部")
    hlabel = dict(HALVES).get(half, "全季")
    rec = split_of(data, my, venue, half)
    prof = profile_of(data, my, venue, half)
    lgp = league_profile_of(data, venue, half)
    rq2 = data.get("rq2", {})
    rq3 = data.get("meta", {}).get("rq3", {})
    meta = data.get("meta", {})

    head = f"""
<div class="tp">
  <div class="tp-hero">
    <div class="tp-hero-top">
      <div class="tp-title"><span class="tp-mark"></span><h1>战术面板</h1>
        <span class="tp-season">{html.escape(meta.get("season", "CBA 2025–26"))}</span></div>
      <div class="tp-hero-meta"><span class="tp-tag">{vlabel} · {hlabel}</span>
        <span class="tp-snap">数据快照 {html.escape(meta.get("generated_at", ""))} · RQ3 主运行 · 位置层 6/30 格显著</span></div>
    </div>
    <div class="tp-hero-vs">
      <div class="tp-hname">{html.escape(my)}</div>
      <div class="tp-hstyle">{html.escape(data['teams'][my]['style'])}</div>
      <div class="tp-hmid">VS</div>
      <div class="tp-hname r">{html.escape(opp)}</div>
      <div class="tp-hstyle r">{html.escape(data['teams'][opp]['style'])}</div>
    </div>
  </div>
"""

    charts = f"""
  <div class="tp-sec"><h2>一、本赛季打法画像</h2><span class="hint">画像随「球队 + 口径」重算；森林图是全联盟全季估计，不随球队/口径变</span></div>
  <div class="tp-2">
    <div class="tp-chart"><h3>十类战术占比</h3><div class="ch">{html.escape(my)} · {vlabel}/{hlabel} vs 同口径联盟（白线）</div>{svg_profile(data, my, venue, half)}</div>
    <div class="tp-chart"><h3>战术与分差的关联（δ*）</h3><div class="ch">全联盟全季估计，不随球队/口径变；分/队内 SD，横线为 95% CrI</div>{svg_forest(data)}</div>
  </div>

  <div class="tp-sec"><h2>二、同样的战术，在哪终结</h2><span class="hint">四个有显著格的战术各画一张半场：颜色是效应，数字是本队在该区的出手占比</span></div>
  <div class="tp-2b">
    <div class="tp-chart"><h3>四个战术的半场读数</h3><div class="ch">效应＝分/队内 SD（全季）；占比＝本队该区结构（随球队/口径）</div>{zone_board(data, my, venue, half)}</div>
    <div class="tp-stack">
      <div class="tp-chart"><h3>风格对位战绩</h3><div class="ch">随我方风格变，不随口径变；本队风格所在行加粗</div>{svg_matchup(data, my)}</div>
      <div class="tp-chart"><h3>月度场均净胜分</h3><div class="ch">{html.escape(my)} 的赛季走势（按月，不随口径；剔除不足 5 场的月份）</div>{svg_trend(data, my)}</div>
    </div>
  </div>

  <div class="tp-sec"><h2>三、能给教练的 4 张卡</h2><span class="hint">卡片跟随球队与口径：用量、排名、三区结构按当前口径重算；效应值仍是全季估计</span></div>
"""
    cards = cards_html(build_cards(data, my, opp, venue, half))

    cut = data["coef"]["Cut"]["per_sd"]
    pnr = data["coef"]["Pick & Roll Ball Handler"]["per_sd"]
    r2 = rq3.get("r2_full", 0.61)
    oos = rq3.get("oos_r2", 0.474)
    rmse = rq3.get("oos_rmse", 12.48)
    cover = rq3.get("oos_cover", 0.975)
    half_ok = rq3.get("half_consistent", 3)
    half_n = rq3.get("half_total", 9)
    z_n = rq3.get("zone_sig_n", 6)

    foot = f"""
  <div class="tp-foot">
    <div class="tp-foot-top">这张卡能说到哪、不能说到哪
      <details class="tp-more"><summary title="展开详情">?</summary>
        <div class="tp-more-body">
          <h4>1. 这张卡能说到哪</h4>
          <ul>
            <li><b>风格画像</b>：只描述双方主导打法，是“对位提醒”，不参与强弱推断。</li>
            <li><b>赛前准备</b>：赛前额外加战术信息，没有看到能多赢的增量；准备会重点放在节奏、轮换和临场调整。</li>
            <li><b>战术层</b>：只认两条明确证据——空切用量每高一档约 <b>{cut:+.2f} 分/档</b>；挡拆持球用量每高一档约 <b>{pnr:+.2f} 分/档</b>。</li>
            <li><b>位置层</b>：只认 <b>{z_n} 个有明确证据的落位格</b>；没有明确证据的格，不建议硬改。</li>
          </ul>
          <h4>2. 模型量级怎么看</h4>
          <ul>
            <li>训练拟合解释力约 <b>六成</b>（R² {r2:.2f}）；</li>
            <li>换到没见过的比赛，解释力约 <b>四成七</b>（样本外 R² {oos:.3f}）；</li>
            <li>预测与实际平均差约 <b>{rmse:.1f} 分</b>；</li>
            <li>95% 预测区间实际覆盖 <b>{cover * 100:.1f}%</b>，区间表现较好；</li>
            <li>前后半季方向一致的指标只有 <b>{half_ok}/{half_n}</b>，稳定性一般，所以只能当趋势参考。</li>
          </ul>
          <h4>3. 不能怎么用</h4>
          <ul>
            <li>不把它当成“最优战术”清单；</li>
            <li>不承诺执行即取胜；</li>
            <li>不做赛前胜负判断；</li>
            <li>不承诺减少挡拆或调整落位就能多赢分。</li>
          </ul>
          <div class="tp-internal">内部编号：RQ1=画像仅描述；RQ2=赛前加战术无增量；RQ3=战术仅空切/挡拆持球两条、位置仅 {z_n} 个显著格。</div>
        </div>
      </details>
    </div>
    <p><b>这张卡怎么用：</b>风格画像只描述双方怎么打，不判断谁强谁弱；赛前临时加战术信息，没看到能多赢的证据，所以别堆新战术。战术层只认两条明确证据：<b>空切用量每高一档约 {cut:+.2f} 分；挡拆持球每高一档约 {pnr:+.2f} 分</b>。位置层只认 <b>{z_n} 个有明确证据的落位格</b>，其他格不硬改。</p>
    <p><b>模型可信度：</b>训练解释力约六成，换到新比赛约四成七；平均误差约 <b>{rmse:.1f} 分</b>；95% 区间实际覆盖 <b>{cover * 100:.1f}%</b>；但前后半季方向一致的只有 <b>{half_ok}/{half_n}</b>，稳定性一般。</p>
    <p><b>使用边界：</b>这是准备会参考，不做赛前胜负判断；不承诺执行即取胜；不承诺减少挡拆或调整落位就能多赢分。</p>
  </div>
</div>
"""
    return head + charts + cards + foot


def render_page(data: dict, my: str, opp: str, venue: str = "all", half: str = "all", static: bool = True) -> str:
    body = render_body(data, my, opp, venue, half)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CBA 战术面板 · {html.escape(my)} vs {html.escape(opp)}</title>
{CSS}</head>
<body class="stApp"><div class="block-container">{body}</div></body></html>"""
