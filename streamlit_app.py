#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3D装柜程序 + 分层二维俯视图 + 工人打印作业单（修复重复ID报错）
"""
import streamlit as st
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
import copy
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="3D装柜程序", page_icon="📦", layout="wide")

STANDARD_CONTAINERS = {
    "20尺标准柜": {"L": 580, "W": 235, "H": 238},
    "40尺标准柜": {"L": 1180, "W": 235, "H": 238},
    "40尺高柜": {"L": 1180, "W": 235, "H": 268},
}

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5"
]


@dataclass
class Item:
    name: str
    L: float
    W: float
    H: float
    quantity: int = 1
    color: Optional[str] = None
    rotate_mode: str = "仅水平旋转"

    def volume(self):
        return self.L * self.W * self.H

    def orientations(self):
        if self.rotate_mode == "不可旋转":
            return [(self.L, self.W, self.H)]
        elif self.rotate_mode == "仅水平旋转":
            return list(set([(self.L, self.W, self.H), (self.W, self.L, self.H)]))
        else:
            dims = [self.L, self.W, self.H]
            orients = set()
            for a, b, c in [
                (dims[0], dims[1], dims[2]),
                (dims[0], dims[2], dims[1]),
                (dims[1], dims[0], dims[2]),
                (dims[1], dims[2], dims[0]),
                (dims[2], dims[0], dims[1]),
                (dims[2], dims[1], dims[0]),
            ]:
                orients.add((a, b, c))
            return list(orients)


@dataclass
class PlacedItem:
    name: str
    order_no: int
    x: float
    y: float
    z: float
    L: float
    W: float
    H: float
    color: str


class Container:
    def __init__(self, L, W, H, name="自定义柜"):
        self.L, self.W, self.H = L, W, H
        self.name = name
        self.placed: List[PlacedItem] = []
        self.unfitted: List[Item] = []

    @property
    def volume(self):
        return self.L * self.W * self.H

    def used_volume(self):
        return sum(p.L * p.W * p.H for p in self.placed)

    def utilization(self):
        return self.used_volume() / self.volume * 100 if self.volume else 0

    def can_place(self, x, y, z, l, w, h):
        if x + l > self.L + 1e-6 or y + w > self.W + 1e-6 or z + h > self.H + 1e-6:
            return False
        if x < -1e-6 or y < -1e-6 or z < -1e-6:
            return False
        for p in self.placed:
            if not (x + l <= p.x + 1e-6 or p.x + p.L <= x + 1e-6 or
                    y + w <= p.y + 1e-6 or p.y + p.W <= y + 1e-6 or
                    z + h <= p.z + 1e-6 or p.z + p.H <= z + 1e-6):
                return False
        return True

    def get_candidates(self):
        cands = [(0.0, 0.0, 0.0)]
        for p in self.placed:
            cands += [(p.x + p.L, p.y, p.z), (p.x, p.y + p.W, p.z), (p.x, p.y, p.z + p.H)]
        unique = list(set((round(x, 4), round(y, 4), round(z, 4)) for x, y, z in cands))
        unique.sort(key=lambda p: (p[2], p[1], p[0]))
        return unique


def pack_items(container, items):
    item_list = []
    for idx, item in enumerate(items):
        for q in range(item.quantity):
            ni = copy.deepcopy(item)
            ni.quantity = 1
            ni.name = f"{item.name}-{q+1}" if item.quantity > 1 else item.name
            ni.color = COLORS[idx % len(COLORS)]
            item_list.append(ni)

    item_list.sort(key=lambda x: x.volume(), reverse=True)

    for order_idx, item in enumerate(item_list):
        best_pos, best_orient = None, None
        for orient in item.orientations():
            l, w, h = orient
            for cx, cy, cz in container.get_candidates():
                if container.can_place(cx, cy, cz, l, w, h):
                    if best_pos is None or cz < best_pos[2] or (abs(cz - best_pos[2]) < 1e-6 and cy < best_pos[1]):
                        best_pos = (cx, cy, cz)
                        best_orient = (l, w, h)
        if best_pos:
            px, py, pz = best_pos
            pl, pw, ph = best_orient
            container.placed.append(
                PlacedItem(
                    name=item.name,
                    order_no=order_idx + 1,
                    x=px, y=py, z=pz,
                    L=pl, W=pw, H=ph,
                    color=item.color
                )
            )
        else:
            container.unfitted.append(item)
    return container


def make_box(x, y, z, l, w, h, color, name):
    v = np.array([
        [x, y, z], [x + l, y, z], [x + l, y + w, z], [x, y + w, z],
        [x, y, z + h], [x + l, y, z + h], [x + l, y + w, z + h], [x, y + w, z + h]
    ])
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]
    return go.Mesh3d(
        x=v[:, 0], y=v[:, 1], z=v[:, 2],
        i=i, j=j, k=k,
        color=color,
        opacity=0.85,
        name=name,
        hovertext=f"{name} 顺序#{name.split('-')[-1]}<br>{l:.0f}×{w:.0f}×{h:.0f}",
        hoverinfo="text",
        flatshading=True,
        showlegend=False,
        lighting=dict(ambient=0.65, diffuse=0.9, specular=0.3),
        lightposition=dict(x=1200, y=1200, z=2500)
    )


def create_3d(container):
    fig = go.Figure()
    L, W, H = container.L, container.W, container.H

    edges = [
        ([0, L], [0, 0], [0, 0]), ([L, L], [0, W], [0, 0]), ([L, 0], [W, W], [0, 0]), ([0, 0], [W, 0], [0, 0]),
        ([0, L], [0, 0], [H, H]), ([L, L], [0, W], [H, H]), ([L, 0], [W, W], [H, H]), ([0, 0], [W, 0], [H, H]),
        ([0, 0], [0, 0], [0, H]), ([L, L], [0, 0], [0, H]), ([L, L], [W, W], [0, H]), ([0, 0], [W, W], [0, H]),
    ]
    for xe, ye, ze in edges:
        fig.add_trace(go.Scatter3d(x=xe, y=ye, z=ze, mode="lines",
                                   line=dict(color="#333333", width=6),
                                   showlegend=False, hoverinfo="skip"))

    for p in container.placed:
        fig.add_trace(make_box(p.x, p.y, p.z, p.L, p.W, p.H, p.color, p.name))
        edges_i = [
            ([p.x, p.x + p.L], [p.y, p.y], [p.z, p.z]),
            ([p.x + p.L, p.x + p.L], [p.y, p.y + p.W], [p.z, p.z]),
            ([p.x + p.L, p.x], [p.y + p.W, p.y + p.W], [p.z, p.z]),
            ([p.x, p.x], [p.y + p.W, p.y], [p.z, p.z]),
            ([p.x, p.x + p.L], [p.y, p.y], [p.z + p.H, p.z + p.H]),
            ([p.x + p.L, p.x + p.L], [p.y, p.y + p.W], [p.z + p.H, p.z + p.H]),
            ([p.x + p.L, p.x], [p.y + p.W, p.y + p.W], [p.z + p.H, p.z + p.H]),
            ([p.x, p.x], [p.y + p.W, p.y], [p.z + p.H, p.z + p.H]),
            ([p.x, p.x], [p.y, p.y], [p.z, p.z + p.H]),
            ([p.x + p.L, p.x + p.L], [p.y, p.y], [p.z, p.z + p.H]),
            ([p.x + p.L, p.x + p.L], [p.y + p.W, p.y + p.W], [p.z, p.z + p.H]),
            ([p.x, p.x], [p.y + p.W, p.y + p.W], [p.z, p.z + p.H]),
        ]
        for xe, ye, ze in edges_i:
            fig.add_trace(go.Scatter3d(x=xe, y=ye, z=ze, mode="lines",
                                       line=dict(color="#000000", width=1.5),
                                       showlegend=False, hoverinfo="skip"))

    fig.update_layout(
        title=dict(text=f"{container.name}  |  利用率 {container.utilization():.1f}%  |  已装 {len(container.placed)} 件  |  未装 {len(container.unfitted)} 件",
                   font=dict(size=15)),
        scene=dict(
            xaxis_title=dict(text="Length (cm) 柜长", font=dict(size=14)),
            yaxis_title=dict(text="Width (cm) 柜宽", font=dict(size=14)),
            zaxis_title=dict(text="Height (cm) 高度", font=dict(size=14)),
            xaxis=dict(range=[0, L], backgroundcolor="#f7f7f7", tickfont=dict(size=12)),
            yaxis=dict(range=[0, W], backgroundcolor="#f7f7f7", tickfont=dict(size=12)),
            zaxis=dict(range=[0, H], backgroundcolor="#f7f7f7", tickfont=dict(size=12)),
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2))
        ),
        margin=dict(l=0, r=0, t=60, b=0),
        height=650,
        font=dict(family="Microsoft YaHei, SimHei, Arial, sans-serif")
    )
    return fig


def get_layers(placed_list: List[PlacedItem]) -> List[Tuple[float, List[PlacedItem]]]:
    """按Z起始高度分组分层"""
    z_vals = sorted(set(round(p.z, 3) for p in placed_list))
    layers = []
    for z in z_vals:
        layer_boxes = [p for p in placed_list if abs(p.z - z) < 1e-3]
        layers.append((z, layer_boxes))
    return layers


def draw_layer_plot(container, z_base, box_list):
    L, W = container.L, container.W
    fig = go.Figure()
    # 柜子外框
    fig.add_shape(type="rect", x0=0, y0=0, x1=L, y1=W,
                  line=dict(color="black", width=3), fillcolor="white")
    for b in box_list:
        fig.add_shape(type="rect",
                      x0=b.x, y0=b.y,
                      x1=b.x + b.L, y1=b.y + b.W,
                      line=dict(color="black", width=1.2),
                      fillcolor=b.color, opacity=0.65)
        # 文字标注：顺序号 + 名称
        cx = b.x + b.L / 2
        cy = b.y + b.W / 2
        fig.add_annotation(x=cx, y=cy,
                           text=f"#{b.order_no}<br>{b.name}",
                           showarrow=False, font=dict(size=9, color="black"),
                           align="center")
    fig.update_layout(
        title=f"分层俯视图｜基准高度 Z = {z_base:.1f} cm",
        width=900,
        height=420,
        xaxis=dict(range=[-10, L + 10], title="柜长 X (cm)"),
        yaxis=dict(range=[-10, W + 10], title="柜宽 Y (cm)"),
        annotations=[
            dict(x=L * 0.95, y=W / 2, text="👉 柜门", showarrow=False, font=dict(size=12)),
            dict(x=10, y=W / 2, text="柜里面", showarrow=False, font=dict(size=12))
        ],
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


# ================= UI =================
st.title("📦 3D 装柜程序（分层俯视图 + 工人作业单）")
st.caption("鼠标左键拖动旋转 · 滚轮缩放 · 右键平移")

with st.sidebar:
    st.header("① 选择柜子")
    ctype = st.selectbox("柜子类型", list(STANDARD_CONTAINERS.keys()) + ["自定义尺寸"])
    if ctype == "自定义尺寸":
        c1, c2, c3 = st.columns(3)
        with c1: cL = st.number_input("长L", 10.0, value=590.0, step=10.0)
        with c2: cW = st.number_input("宽W", 10.0, value=235.0, step=5.0)
        with c3: cH = st.number_input("高H", 10.0, value=239.0, step=5.0)
        cont_L, cont_W, cont_H, cont_name = cL, cW, cH, "自定义柜"
    else:
        info = STANDARD_CONTAINERS[ctype]
        cont_L, cont_W, cont_H = info["L"], info["W"], info["H"]
        cont_name = ctype
        st.info(f"内尺寸: {cont_L}×{cont_W}×{cont_H} cm\n体积约 {cont_L*cont_W*cont_H/1e6:.2f} m³")

st.subheader("货物列表")
if "items_df" not in st.session_state:
    st.session_state.items_df = pd.DataFrame([
        {"名称": "纸箱A", "长(cm)": 60, "宽(cm)": 40, "高(cm)": 50, "数量": 12, "旋转方式": "仅水平旋转"},
    ])

b1, b2, b3, b4 = st.columns(4)
with b1:
    if st.button("➕ 添加一行", use_container_width=True):
        new_row = pd.DataFrame([{"名称": "新货物", "长(cm)": 50, "宽(cm)": 40, "高(cm)": 30, "数量": 1, "旋转方式": "仅水平旋转"}])
        st.session_state.items_df = pd.concat([st.session_state.items_df, new_row], ignore_index=True)
        st.rerun()
with b2:
    if st.button("📋 添加示例", use_container_width=True):
        st.session_state.items_df = pd.DataFrame([
            {"名称": "纸箱A", "长(cm)": 60, "宽(cm)": 40, "高(cm)": 50, "数量": 15, "旋转方式": "仅水平旋转"},
            {"名称": "纸箱B", "长(cm)": 50, "宽(cm)": 40, "高(cm)": 40, "数量": 10, "旋转方式": "仅水平旋转"},
        ])
        st.rerun()
with b3:
    if st.button("🗑️ 清空", use_container_width=True):
        st.session_state.items_df = pd.DataFrame(columns=["名称", "长(cm)", "宽(cm)", "高(cm)", "数量", "旋转方式"])
        st.rerun()
with b4:
    if st.button("💾 保存修改", use_container_width=True):
        st.success("已保存")
        st.rerun()

edited_df = st.data_editor(
    st.session_state.items_df,
    num_rows="fixed",
    use_container_width=True,
    hide_index=True,
    column_config={
        "名称": st.column_config.TextColumn("名称", width="medium"),
        "长(cm)": st.column_config.NumberColumn("长(cm)", min_value=1, max_value=2000, step=1, format="%d"),
        "宽(cm)": st.column_config.NumberColumn("宽(cm)", min_value=1, max_value=2000, step=1, format="%d"),
        "高(cm)": st.column_config.NumberColumn("高(cm)", min_value=1, max_value=2000, step=1, format="%d"),
        "数量": st.column_config.NumberColumn("数量", min_value=1, max_value=9999, step=1, format="%d"),
        "旋转方式": st.column_config.SelectboxColumn(
            "旋转方式",
            options=["不可旋转", "仅水平旋转", "完全可旋转"],
            required=True,
            width="medium"
        ),
    },
    key="stable_editor"
)
st.session_state.temp_df = edited_df

st.divider()
if st.button("🚀 开始装柜", type="primary"):
    df = st.session_state.get("temp_df", st.session_state.items_df).copy()
    st.session_state.items_df = df
    df = df.dropna(subset=["名称"])
    if df.empty:
        st.error("请至少添加一件货物")
        st.stop()
    items = []
    for _, r in df.iterrows():
        try:
            items.append(Item(
                name=str(r["名称"]).strip(),
                L=float(r["长(cm)"]),
                W=float(r["宽(cm)"]),
                H=float(r["高(cm)"]),
                quantity=int(r["数量"]),
                rotate_mode=str(r["旋转方式"]) if pd.notna(r["旋转方式"]) else "仅水平旋转"
            ))
        except Exception as e:
            st.error(f"数据错误：{e}")
            st.stop()
    with st.spinner("计算装载 + 生成分层俯视图……"):
        cont = Container(cont_L, cont_W, cont_H, cont_name)
        cont = pack_items(cont, items)
    st.session_state.result = cont
    st.session_state.has_result = True
    st.rerun()

if st.session_state.get("has_result"):
    cont = st.session_state.result
    st.success("✅ 计算完成！")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("柜子体积", f"{cont.volume/1e6:.2f} m³")
    m2.metric("已装体积", f"{cont.used_volume()/1e6:.2f} m³")
    m3.metric("利用率", f"{cont.utilization():.1f}%")
    m4.metric("已装件数", len(cont.placed))
    m5.metric("未装件数", len(cont.unfitted))

    t1, t2, t3, t4, t5 = st.tabs([
        "📊 3D可视化",
        "🗺️ 分层俯视图",
        "📋 装载顺序明细",
        "⚠️ 未装入",
        "📄 打印作业单"
    ])

    with t1:
        st.info("💡 旋转 3D 图，辅助对照分层图")
        fig3d = create_3d(cont)
        st.plotly_chart(fig3d, use_container_width=True, key="fig3d")

    with t2:
        st.subheader("分层俯视图（从上往下看）")
        if cont.placed:
            layer_list = get_layers(cont.placed)
            for idx, (z, boxes) in enumerate(layer_list):
                fig_layer = draw_layer_plot(cont, z, boxes)
                st.plotly_chart(fig_layer, use_container_width=True, key=f"layer_tab2_{idx}")
        else:
            st.warning("暂无装箱数据")

    with t3:
        if cont.placed:
            data = [{
                "装柜顺序": p.order_no,
                "名称": p.name,
                "X": round(p.x, 1),
                "Y": round(p.y, 1),
                "Z": round(p.z, 1),
                "长": round(p.L, 1),
                "宽": round(p.W, 1),
                "高": round(p.H, 1)
            } for p in cont.placed]
            df_order = pd.DataFrame(data)
            st.dataframe(df_order, use_container_width=True, height=400)
            csv = df_order.to_csv(index=False).encode("utf-8-sig")
            st.download_button("下载顺序CSV", csv, "packing_order.csv", "text/csv")
        else:
            st.warning("没有装入货物")

    with t4:
        if cont.unfitted:
            data = [{"名称": i.name, "长": i.L, "宽": i.W, "高": i.H} for i in cont.unfitted]
            st.dataframe(pd.DataFrame(data), use_container_width=True)
        else:
            st.success("全部装入成功！")

    with t5:
        st.markdown("# 📦 装柜作业单（工人现场指引）")
        st.markdown(f"""
        **柜子类型：{cont.name}**
        柜内尺寸：{cont.L} × {cont.W} × {cont.H} cm
        利用率：{cont.utilization():.1f}%｜合计装入：{len(cont.placed)} 件
        > 作业指引：
        > 1. 对照【分层俯视图】，从 Z=0 底层开始，一层一层往上堆放
        > 2. 图上 # 数字 = 装柜先后顺序，先放编号小的
        > 3. 方向：左边是柜子最里面，右边是柜门
        > 4. 坐标：X=柜长方向，Y=柜宽方向，Z=离地高度
        """)
        if cont.placed:
            layer_list = get_layers(cont.placed)
            for idx, (z, boxes) in enumerate(layer_list):
                fig_layer = draw_layer_plot(cont, z, boxes)
                st.plotly_chart(fig_layer, use_container_width=True, key=f"layer_print_{idx}")
            data_print = [{
                "顺序": p.order_no,
                "货品名称": p.name,
                "X位置": round(p.x, 1),
                "Y位置": round(p.y, 1),
                "Z高度": round(p.z, 1),
                "货品长": round(p.L, 1),
                "货品宽": round(p.W, 1),
                "货品高": round(p.H, 1)
            } for p in cont.placed]
            st.dataframe(pd.DataFrame(data_print), use_container_width=True)
        else:
            st.warning("暂无货物")
        st.markdown("---")
        st.markdown("打印：浏览器 `Ctrl + P`，可直接打印或另存为 PDF 发给仓库")
