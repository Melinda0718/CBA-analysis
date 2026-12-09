# -*- coding: utf-8 -*-
"""percent 格式（`# %%` 分隔）与 Jupyter notebook 互转。

为什么需要它
------------
本文件夹的规则是「notebook 是唯一源文件，`scripts/reference_snapshot/*.py` 是从 notebook 导出的参考副本」。
这个脚本负责两个方向：

    python nb_percent.py to_ipynb  source.py     target.ipynb
    python nb_percent.py to_percent target.ipynb source.py

约定
----
* 以 `# %%` 开头的行开始一个新单元；`# %% [markdown]` 是 markdown 单元，其余是代码单元。
* markdown 单元的每一行以 `# ` 开头；单独一个 `#` 表示空行。
* 文件首行的 `# -*- coding: utf-8 -*-` 不会被写进 notebook，导出时会自动补回。
"""
import hashlib
import json
import sys

KERNELS = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
NBFORMAT = 4
NBFORMAT_MINOR = 5


# --------------------------------------------------------------------------- percent → cells
def parse_percent(text):
    """把 percent 源拆成 [(kind, text)]，kind ∈ {"code", "markdown"}。"""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[0].startswith("# -*- coding"):
        lines = lines[1:]
    blocks, kind, buf, started = [], "code", [], False
    for ln in lines:
        if ln.startswith("# %%"):
            if started:
                blocks.append((kind, _block_text(kind, buf)))
            started = True
            kind = "markdown" if ln.strip() == "# %% [markdown]" else "code"
            buf = []
        else:
            buf.append(ln)
    if started:
        blocks.append((kind, _block_text(kind, buf)))
    return [(k, t) for k, t in blocks if t.strip()]


def _block_text(kind, buf):
    text = "\n".join(buf).strip("\n")
    return _to_markdown_source(text.split("\n")) if kind == "markdown" else text


def _to_markdown_source(lines):
    out = []
    for ln in lines:
        if ln.strip() == "#":
            out.append("")
        elif ln.startswith("# "):
            out.append(ln[2:])
        elif ln.startswith("#"):
            out.append(ln[1:].lstrip())
        else:
            out.append(ln)
    return "\n".join(out)


def _to_markdown_lines(md):
    return ["# " + ln if ln.strip() else "#" for ln in md.split("\n")]


# --------------------------------------------------------------------------- cells → percent
def cells_to_percent(cells, coding=True):
    parts = []
    for kind, text in cells:
        if kind == "markdown":
            parts.append("# %% [markdown]\n" + "\n".join(_to_markdown_lines(text)))
        else:
            parts.append("# %%\n" + text)
    body = "\n\n".join(parts)
    head = "# -*- coding: utf-8 -*-\n" if coding else ""
    return head + body + "\n"


# --------------------------------------------------------------------------- notebook io
def write_ipynb(cells, path):
    nb_cells = []
    for i, (kind, text) in enumerate(cells):
        src = text.split("\n")
        source = [s + "\n" for s in src[:-1]] + [src[-1]]
        cell = {"cell_type": kind, "id": hashlib.sha1(f"{i}|{text[:120]}".encode("utf-8")).hexdigest()[:8],
                "metadata": {}, "source": source}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb_cells.append(cell)
    nb = {"cells": nb_cells,
          "metadata": {"kernelspec": KERNELS, "language_info": {"name": "python", "version": "3.13.5"}},
          "nbformat": NBFORMAT, "nbformat_minor": NBFORMAT_MINOR}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return len(nb_cells)


def read_ipynb(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    cells = []
    for c in nb["cells"]:
        text = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        kind = "markdown" if c["cell_type"] == "markdown" else "code"
        cells.append((kind, text.rstrip("\n")))
    return cells


def main(argv):
    if len(argv) != 4 or argv[1] not in ("to_ipynb", "to_percent"):
        print(__doc__)
        return 2
    mode, src, dst = argv[1], argv[2], argv[3]
    if mode == "to_ipynb":
        with open(src, encoding="utf-8") as f:
            cells = parse_percent(f.read())
        n = write_ipynb(cells, dst)
        print(f"[nb] {src} → {dst}（{n} 个单元）")
    else:
        cells = read_ipynb(src)
        with open(dst, "w", encoding="utf-8") as f:
            f.write(cells_to_percent(cells))
        print(f"[nb] {src} → {dst}（{len(cells)} 个单元）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
