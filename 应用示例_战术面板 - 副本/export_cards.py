# -*- coding: utf-8 -*-
"""把面板的 4 张决策卡单独导出，方便改文案/顺序后快速看效果。

用法：
    .venv\\Scripts\\python export_cards.py
    .venv\\Scripts\\python export_cards.py --my 北京北汽 --opp 上海久事 --venue home --half h2

生成（都在本目录）：
    决策卡_示例场.json   卡片的结构化数据（kind/title/action/why/chips/conf）
    决策卡_示例场.html   只含这些卡的独立页面，双击即可看，不依赖 Streamlit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from panel_core import CSS, HALVES, VENUES, build_cards, cards_html, load_data

HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--my", default="广东东阳光")
    ap.add_argument("--opp", default="辽宁本钢")
    ap.add_argument("--venue", default="all", choices=[k for k, _ in VENUES])
    ap.add_argument("--half", default="all", choices=[k for k, _ in HALVES])
    ap.add_argument("--stem", default="决策卡_示例场")
    args = ap.parse_args()

    data = load_data(HERE / "panel_data.json")
    cards = build_cards(data, args.my, args.opp, args.venue, args.half)

    meta = {
        "scene": {"my": args.my, "opp": args.opp, "venue": args.venue, "half": args.half},
        "cards": cards,
    }
    (HERE / f"{args.stem}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>决策卡 · {args.my} vs {args.opp}</title>
{CSS}
<style>body{{margin:0;background:#0a0f17;padding:24px;}}.wrap{{max-width:1180px;margin:0 auto;}}
.meta{{color:#8fa3bd;font-size:12px;margin:0 0 12px;}}</style>
</head>
<body class="stApp"><div class="wrap">
  <p class="meta">示例场：{args.my} vs {args.opp} ｜ 口径 {dict(VENUES)[args.venue]} · {dict(HALVES)[args.half]} ｜
  共 {len(cards)} 张卡（主要进攻方向 / 避免进攻方向 / 最终落位地区 / 对手风格）</p>
  {cards_html(cards)}
</div></body></html>"""
    (HERE / f"{args.stem}.html").write_text(page, encoding="utf-8")

    print(f"[ok] {len(cards)} 张卡 -> {args.stem}.json / {args.stem}.html")
    for c in cards:
        print(f"  - [{c['kind_label']}] {c['title']}  (置信度 {c['conf']})")


if __name__ == "__main__":
    main()
