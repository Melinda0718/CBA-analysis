# -*- coding: utf-8 -*-
"""生成战术面板的静态 HTML 预览（无需 Streamlit）。

用法：
    python make_preview.py
    python make_preview.py --my 北京北汽 --opp 上海久事 --venue home --half h2
"""
from __future__ import annotations

import argparse
from pathlib import Path

from panel_core import HALVES, VENUES, load_data, render_page

HERE = Path(__file__).resolve().parent


def main() -> None:
    data = load_data()
    parser = argparse.ArgumentParser()
    parser.add_argument("--my", default="广东东阳光")
    parser.add_argument("--opp", default="辽宁本钢")
    parser.add_argument("--venue", default="all", choices=[k for k, _ in VENUES])
    parser.add_argument("--half", default="all", choices=[k for k, _ in HALVES])
    parser.add_argument("--out", default=str(HERE / "panel_preview.html"))
    args = parser.parse_args()

    if args.my not in data["teams"] or args.opp not in data["teams"]:
        raise SystemExit(f"球队名不存在：{args.my} / {args.opp}")
    if args.my == args.opp:
        raise SystemExit("请选择两支不同的球队")

    html = render_page(data, args.my, args.opp, args.venue, args.half, static=True)
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
