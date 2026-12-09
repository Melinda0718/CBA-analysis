# -*- coding: utf-8 -*-
"""应用示例：战术面板 · Streamlit 交互版（v2，对齐 RQ2 / RQ3）。

运行：
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from panel_core import CSS, HALVES, VENUES, compact_html, load_data, render_body

st.set_page_config(page_title="CBA 战术面板 · 应用示例", page_icon="🏀", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
# Streamlit 的顶栏是固定定位的；panel_core 的通用样式把 block-container 的上内边距压到
# 1rem，正好会把标题卡喂到顶栏下面。这里只给 Streamlit 版补回安全距离。
st.markdown(
    "<style>"
    "[data-testid='stHeader']{background:transparent;}"
    ".block-container{padding-top:3.6rem !important;}"
    "</style>",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _data():
    return load_data()


data = _data()
teams = sorted(data["teams"])

with st.sidebar:
    st.markdown("### 对阵设置")
    my = st.selectbox("我方球队", teams, index=teams.index("广东东阳光"))
    opp = st.selectbox("对手球队", teams, index=teams.index("辽宁本钢"))
    venue = st.radio("口径 · 主客场", [k for k, _ in VENUES], index=0, horizontal=True,
                     format_func=dict(VENUES).get)
    half = st.radio("口径 · 赛季阶段", [k for k, _ in HALVES], index=0, horizontal=True,
                    format_func=dict(HALVES).get)

    st.markdown("---")
    st.markdown("### 风格分组（20 队）")
    for s in data["styles"]:
        st.markdown(f"**{s['name']}**（{len(s['teams'])} 队）")
        st.caption("、".join(s["teams"]))

if my == opp:
    st.warning("请选择两支不同的球队。")
    st.stop()

st.markdown(compact_html(render_body(data, my, opp, venue, half)), unsafe_allow_html=True)
