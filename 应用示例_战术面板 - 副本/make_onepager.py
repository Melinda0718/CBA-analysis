# -*- coding: utf-8 -*-
"""生成「战术面板示意」一页 A4 PDF（带截图）。

流程：
1. 用 PIL 从两张整页截图里裁出要用的区块（顶部 / 四张卡）；
2. 把图以内嵌 base64 的方式写进一页 A4 HTML（浅色纸张版，适合打印）；
3. 用 Edge/Chrome 的 headless 打印成 PDF。

用法：
    .venv\\Scripts\\python make_onepager.py
    .venv\\Scripts\\python make_onepager.py --top shot_top.png --cards shot_cards.png
"""
from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_TOP = Path(tempfile.gettempdir()) / "shot_top.png"
DEFAULT_CARDS = Path(tempfile.gettempdir()) / "shot_cards.png"
OUT_PDF = HERE / "战术面板示意_一页纸.pdf"

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]


def crop_b64(path: Path, box: tuple[int, int, int, int]) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB").crop(box)
        buf = tempfile.SpooledTemporaryFile()
        im.save(buf, format="PNG", optimize=True)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")


def scope_line() -> str:
    """同一支队、三种口径下的空切占比，用来提示“口径只改用量，不改效应”。"""
    import json
    data = json.loads((HERE / "panel_data.json").read_text(encoding="utf-8"))
    team = data["teams"]["广东东阳光"]["splits"]
    keys = [("all_all", "全季"), ("home_h2", "主场 · 后半季"), ("away_h1", "客场 · 前半季")]
    return "".join(
        f'<div><em>{team[k]["profile"]["Cut"] * 100:.1f}%</em><span>{label}</span></div>'
        for k, label in keys
    )


def build_html(top_b64: str, cards_b64: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>战术面板 · 一页纸</title>
<style>
  @page {{ size: A4; margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #fff; color: #16202b;
         font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
         -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  .page {{ width: 210mm; height: 297mm; padding: 11mm 12mm 9mm; display: flex; flex-direction: column; }}
  header {{ border-bottom: 1.6pt solid #16202b; padding-bottom: 2.4mm; }}
  h1 {{ margin: 0; font-size: 19pt; letter-spacing: .5pt; }}
  h1 b {{ color: #e0632c; }}
  h1 span {{ font-size: 9.5pt; font-weight: 400; color: #5d6b7a; margin-left: 2mm; }}
  .sub {{ margin-top: 1.4mm; font-size: 8pt; color: #5d6b7a; line-height: 1.5; }}
  figure {{ margin: 3mm 0 0; }}
  img {{ display: block; width: 100%; border: 1px solid #d8dee6; border-radius: 1.2mm; }}
  figcaption {{ margin-top: 1.1mm; font-size: 7pt; color: #5d6b7a; line-height: 1.45; }}
  .cols {{ display: grid; grid-template-columns: 1.05fr 1fr 1.05fr; gap: 5mm; margin-top: 3mm; }}
  h2 {{ margin: 0 0 1.8mm; font-size: 10pt; color: #16202b;
        border-left: 2.2pt solid #e0632c; padding-left: 1.8mm; }}
  ol, ul {{ margin: 0; padding-left: 4.2mm; }}
  li {{ font-size: 8pt; line-height: 1.66; margin-bottom: .7mm; }}
  p {{ margin: 0 0 1.4mm; font-size: 8pt; line-height: 1.66; }}
  b {{ color: #16202b; }}
  .neg {{ color: #b4443a; }}
  .pos {{ color: #1f7a5a; }}
  .cards-fig {{ margin-top: 3mm; }}
  .cards-fig img {{ width: 100%; }}
  .strip {{ margin-top: 4mm; border: 1px solid #d8dee6; border-left: 2.4pt solid #e0632c;
            border-radius: 1.2mm; padding: 2.4mm 3mm; display: flex; gap: 4mm; align-items: baseline; }}
  .strip b {{ font-size: 8pt; white-space: nowrap; }}
  .strip .vals {{ display: flex; gap: 6mm; }}
  .strip .vals div {{ display: flex; flex-direction: column; line-height: 1.15; }}
  .strip .vals em {{ font-style: normal; font-size: 11pt; font-weight: 700; letter-spacing: .2pt; }}
  .strip .vals span {{ font-size: 6.4pt; color: #5d6b7a; margin-top: .6mm; }}
  .strip .note {{ font-size: 6.8pt; color: #5d6b7a; line-height: 1.5; }}
  footer {{ margin-top: auto; border-top: 1px solid #cfd6df; padding-top: 2mm;
            font-size: 6.8pt; color: #5d6b7a; display: flex; justify-content: space-between; gap: 4mm; }}
</style></head>
<body><div class="page">

  <header>
    <h1>战术面板 <b>一页纸</b><span>把 RQ1 画像、RQ2 边界、RQ3 关联翻译成教练看得懂的一页</span></h1>
    <div class="sub">示例场：广东东阳光 vs 辽宁本钢 · 全季 · 全部主客 ｜ CBA 2025–26 常规赛 401 场 / 802 条球队—场次 / 20 队 ｜ 应用示例，不进主结论</div>
  </header>

  <figure>
    <img src="data:image/png;base64,{top_b64}" alt="面板顶部">
    <figcaption>① 顶部：标题条 + 两队主导风格。占比、战绩不再单独排指标条，都在下面的图和卡里。</figcaption>
  </figure>

  <div class="cols">
    <section>
      <h2>这页怎么看</h2>
      <ol>
        <li><b>对阵头</b>：双方主导风格、风格强度、战绩、场均净胜。</li>
        <li><b>十类画像</b>：本队占比，白线是同口径联盟平均；随球队与口径重算。</li>
        <li><b>δ* 森林图</b>：十项效应与 95% 区间，只有空切与挡拆持球稳定。</li>
        <li><b>四张半场</b>：金箭头＝建议把出手移过去，红叉＝那里能减就减。</li>
        <li><b>对位矩阵 / 月度</b>：风格 3×3 战绩，以及按月净胜分。</li>
        <li><b>四张卡</b>：主要进攻方向、避免进攻方向、最终落位区域、对手风格；每张先给一条小图。</li>
      </ol>
    </section>

    <section>
      <h2>四张卡说什么</h2>
      <ul>
        <li><b>主要进攻方向 · 空切</b>：全季 P76，数量别再加；切到客场/前半季掉到 P34，就改说“先补这块”。</li>
        <li><b>避免进攻方向 · 挡拆持球</b>：20.7%，是骨架，改短不改少；负号可能是“落后才堆量”，不能反读。</li>
        <li><b>最终落位区域 · 转换</b>：篮下 <span class="pos">+1.07</span>、中距 <span class="neg">−1.05</span>，两头差 2.12 分。</li>
        <li><b>对手风格 · 对位预案</b>：61%（104 场），是预案不是预测。</li>
      </ul>
    </section>

    <section>
      <h2>口径与边界</h2>
      <p>数据是「球队—场次」级，没有 Q1–Q4、没有赛中比分，所以只切<b>主客场</b>与<b>前半季/后半季</b>。口径影响画像、卡片用量与半场占比，<b>不影响效应值</b>。</p>
      <p>同场关联<b>不是因果</b>；<b>赛前不可预测</b>（RQ2 ΔAUC −0.025～−0.030，区间全跨 0）；30 个战术×区域格只有 6 格区间不含 0。</p>
      <p>不写“最优战术”“照做就能赢”，也不写“少打挡拆就赢”。</p>
    </section>
  </div>

  <figure class="cards-fig">
    <img src="data:image/png;base64,{cards_b64}" alt="四张决策卡">
    <figcaption>② 四张决策卡：用量条（本队 vs 联盟白线）、三区分段条、胜率条带五成线。卡片随球队与口径重算，效应值仍是全季估计。</figcaption>
  </figure>

  <div class="strip">
    <b>口径只改用量，不改效应</b>
    <div class="vals">{scope_line()}</div>
    <span class="note">同一支广东，换个口径空切占比就变；卡片和画像跟着重算，δ* 与 ζ 不随口径变。</span>
  </div>

  <footer>
    <span>R² 0.61 ｜ 样本外 R² 0.474 ｜ 误差 12.48 分 ｜ 95% 覆盖 97.5% ｜ 前后半季同号 3/9</span>
    <span>panel_preview.html · 2026-11-15</span>
  </footer>

</div></body></html>"""


def find_browser() -> str:
    for b in BROWSERS:
        if Path(b).exists():
            return b
    found = shutil.which("msedge") or shutil.which("chrome")
    if found:
        return found
    raise SystemExit("找不到 Edge/Chrome，无法打印 PDF")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", default=str(DEFAULT_TOP))
    ap.add_argument("--cards", default=str(DEFAULT_CARDS))
    args = ap.parse_args()

    top, cards = Path(args.top), Path(args.cards)
    if not top.exists() or not cards.exists():
        raise SystemExit(f"截图不存在：{top} / {cards}")

    html = build_html(
        crop_b64(top, (20, 120, 1230, 330)),
        crop_b64(cards, (25, 60, 1240, 640)),
    )
    html_path = Path(tempfile.gettempdir()) / "panel_onepager.html"
    html_path.write_text(html, encoding="utf-8")

    print(f"[html] {html_path}")
    try:
        browser = find_browser()
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               f"--print-to-pdf={OUT_PDF}", html_path.as_uri()]
        subprocess.run(cmd, check=True, timeout=120)
        print(f"[ok] {OUT_PDF}  ({OUT_PDF.stat().st_size // 1024} KB)")
    except Exception as exc:
        print(f"[warn] 浏览器打印未完成（{type(exc).__name__}）；HTML 已生成，改用 ego 浏览器打印")


if __name__ == "__main__":
    main()
