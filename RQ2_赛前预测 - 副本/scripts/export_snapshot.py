# -*- coding: utf-8 -*-
"""从 notebook 导出 reference_snapshot 下的两个参考脚本。

唯一源文件是 `../CBA_RQ2_赛前预测主线.ipynb`。这个脚本把 notebook 拆成：

    reference_snapshot/pipeline.py     §1–§8（数据、特征、审计、时间折、模型、结果、落盘）
    reference_snapshot/plots_mpl.py    §9（图）

用途只是方便用 git diff / 文本工具审阅。**改这里不会生效**——改 notebook，重跑本脚本。

用法（项目根目录）：

    C:\\Users\\gyz20\\anaconda3\\python.exe RQ2_赛前预测\\scripts\\export_snapshot.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb_percent  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
NB = os.path.join(FOLDER, "CBA_RQ2_赛前预测主线.ipynb")
SNAP = os.path.join(HERE, "reference_snapshot")

PLOT_HEADER = (
    "# -*- coding: utf-8 -*-\n"
    "# 本文件由 scripts/export_snapshot.py 从 notebook 导出，**不要直接编辑**。\n"
    "# 运行顺序：先跑 pipeline.py（生成 CSV），再跑本文件（生成 PNG/PDF/SVG）。\n"
)


def split_at_figures(cells):
    """在「## 9. 图」这个 markdown 单元处切开。"""
    for i, (kind, text) in enumerate(cells):
        if kind == "markdown" and text.lstrip().startswith("## 9."):
            return cells[:i], cells[i:]
    raise RuntimeError("notebook 中找不到以「## 9.」开头的图节 markdown 单元")


def main():
    if not os.path.exists(NB):
        raise FileNotFoundError(f"找不到 notebook：{NB}")
    cells = nb_percent.read_ipynb(NB)
    body, plots = split_at_figures(cells)

    os.makedirs(SNAP, exist_ok=True)
    with open(os.path.join(SNAP, "pipeline.py"), "w", encoding="utf-8") as f:
        f.write(nb_percent.cells_to_percent(body))
    with open(os.path.join(SNAP, "plots_mpl.py"), "w", encoding="utf-8") as f:
        f.write(PLOT_HEADER + "\n" + nb_percent.cells_to_percent(plots, coding=False))
    print(f"[export] pipeline.py  {len(body)} 个单元")
    print(f"[export] plots_mpl.py {len(plots)} 个单元")
    return 0


if __name__ == "__main__":
    sys.exit(main())
