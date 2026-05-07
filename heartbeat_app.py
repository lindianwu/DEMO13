import time
import random
import math
from datetime import datetime
from collections import deque
import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk

# ==================== 坐标系转换工具 ====================
# WGS-84 <-> GCJ-02 核心算法（网上公开的标准转换）
PI = math.pi
A = 6378245.0
EE = 0.00669342162296594323

def _transform_lat(x, y):
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * PI) + 20.0 * math.sin(2.0 * x * PI)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * PI) + 40.0 * math.sin(y / 3.0 * PI)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * PI) + 320 * math.sin(y * PI / 30.0)) * 2.0 / 3.0
    return ret

def _transform_lon(x, y):
    ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * PI) + 20.0 * math.sin(2.0 * x * PI)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * PI) + 40.0 * math.sin(x / 3.0 * PI)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * PI) + 300.0 * math.sin(x / 30.0 * PI)) * 2.0 / 3.0
    return ret

def wgs84_to_gcj02(lon, lat):
    """WGS84 转 GCJ02"""
    dlat = _transform_lat(lon - 105.0, lat - 35.0)
    dlon = _transform_lon(lon - 105.0, lat - 35.0)
    radlat = lat / 180.0 * PI
    magic = math.sin(radlat)
    magic = 1 - EE * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((A * (1 - EE)) / (magic * sqrtmagic) * PI)
    dlon = (dlon * 180.0) / (A / sqrtmagic * math.cos(radlat) * PI)
    return lon + dlon, lat + dlat

def gcj02_to_wgs84(lon, lat):
    """GCJ02 转 WGS84（迭代逼近）"""
    if out_of_china(lon, lat):
        return lon, lat
    wgs_lon, wgs_lat = lon, lat
    for _ in range(5):
        temp_lon, temp_lat = wgs84_to_gcj02(wgs_lon, wgs_lat)
        delta_lon = temp_lon - lon
        delta_lat = temp_lat - lat
        if abs(delta_lon) < 1e-7 and abs(delta_lat) < 1e-7:
            break
        wgs_lon -= delta_lon
        wgs_lat -= delta_lat
    return wgs_lon, wgs_lat

def out_of_china(lon, lat):
    """粗略判断是否在中国境外"""
    return not (72.004 <= lon <= 137.8347 and 0.8293 <= lat <= 55.8271)

# ==================== 页面配置 ====================
st.set_page_config(page_title="无人机导航与监控", layout="wide")

# -------------------- 侧边栏：页面选择 + 坐标系设置 --------------------
st.sidebar.title("功能页面")
page = st.sidebar.radio("导航", ["航线规划", "飞行监控"])

st.sidebar.markdown("---")
st.sidebar.subheader("坐标系设置")
coord_system = st.sidebar.radio(
    "输入坐标系",
    ["WGS-84", "GCJ-02 (高德/百度)"],
    index=1,  # 默认 GCJ-02
    key="coord_system"
)

# -------------------- 全局默认坐标（南京科技职业学院） --------------------
# 图片中 A 点 (32.2322, 118.749), B 点 (32.2343, 118.749)
# 这些默认值是 GCJ-02 坐标（因为界面默认勾选 GCJ-02）
DEFAULT_A_LAT = 32.2322
DEFAULT_A_LON = 118.749
DEFAULT_B_LAT = 32.2343
DEFAULT_B_LON = 118.749

# -------------------- 障碍物生成函数 --------------------
def generate_obstacles(a_lat, a_lon, b_lat, b_lon, num=8):
    """在 A、B 点连线上及两侧生成随机障碍物"""
    obstacles = []
    np.random.seed(42)  # 固定种子，让障碍物位置稳定
    for i in range(1, num + 1):
        frac = i / (num + 1)
        lat = a_lat + (b_lat - a_lat) * frac + np.random.uniform(-0.0003, 0.0003)
        lon = a_lon + (b_lon - a_lon) * frac + np.random.uniform(-0.0003, 0.0003)
        height = np.random.uniform(15, 45)  # 障碍物高度 15-45 米
        obstacles.append({"lat": lat, "lon": lon, "height": height})
    return obstacles

# ==================== 航线规划页面 ====================
if page == "航线规划":
    st.title("🗺️ 航线规划与3D地图")
    st.markdown("设置起点 A 和终点 B 坐标，观察航线与障碍物")

    # 根据选择的坐标系转换到 WGS-84 用于地图显示
    if coord_system == "GCJ-02 (高德/百度)":
        a_lon, a_lat = gcj02_to_wgs84(DEFAULT_A_LON, DEFAULT_A_LAT)
        b_lon, b_lat = gcj02_to_wgs84(DEFAULT_B_LON, DEFAULT_B_LAT)
        convert_func = gcj02_to_wgs84
    else:
        a_lon, a_lat = DEFAULT_A_LON, DEFAULT_A_LAT
        b_lon, b_lat = DEFAULT_B_LON, DEFAULT_B_LAT
        convert_func = lambda lon, lat: (lon, lat)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🟢 起点 A")
        a_lat_input = st.number_input("A 点纬度", value=DEFAULT_A_LAT, format="%.6f", key="a_lat")
        a_lon_input = st.number_input("A 点经度", value=DEFAULT_A_LON, format="%.6f", key="a_lon")
        if st.button("设置A点"):
            # 将输入的坐标按当前坐标系转换后存储到 session
            st.session_state.a_lat = a_lat_input
            st.session_state.a_lon = a_lon_input
            st.success(f"A点已设：{a_lat_input}, {a_lon_input} ({coord_system})")
    with col2:
        st.markdown("### 🔴 终点 B")
        b_lat_input = st.number_input("B 点纬度", value=DEFAULT_B_LAT, format="%.6f", key="b_lat")
        b_lon_input = st.number_input("B 点经度", value=DEFAULT_B_LON, format="%.6f", key="b_lon")
        if st.button("设置B点"):
            st.session_state.b_lat = b_lat_input
            st.session_state.b_lon = b_lon_input
            st.success(f"B点已设：{b_lat_input}, {b_lon_input} ({coord_system})")

    # 飞行高度参数
    st.markdown("---")
    flight_height = st.number_input("设定飞行高度 (m)", value=50, min_value=10, max_value=200, step=5)

    # 使用 session_state 中的坐标，若无则用默认值
    a_lat = st.session_state.get("a_lat", DEFAULT_A_LAT)
    a_lon = st.session_state.get("a_lon", DEFAULT_A_LON)
    b_lat = st.session_state.get("b_lat", DEFAULT_B_LAT)
    b_lon = st.session_state.get("b_lon", DEFAULT_B_LON)

    # 转换为 WGS-84 坐标
    if coord_system == "GCJ-02 (高德/百度)":
        a_lon_wgs, a_lat_wgs = gcj02_to_wgs84(a_lon, a_lat)
        b_lon_wgs, b_lat_wgs = gcj02_to_wgs84(b_lon, b_lat)
    else:
        a_lon_wgs, a_lat_wgs = a_lon, a_lat
        b_lon_wgs, b_lat_wgs = b_lon, b_lat

    # 生成障碍物
    obstacles = generate_obstacles(a_lat_wgs, a_lon_wgs, b_lat_wgs, b_lon_wgs)

    # 构建 pydeck 图层
    # A 点（绿色）
    a_layer = pdk.Layer(
        "ScatterplotLayer",
        data=pd.DataFrame([{"lat": a_lat_wgs, "lon": a_lon_wgs}]),
        get_position=["lon", "lat"],
        get_radius=8,
        get_color=[0, 255, 0, 200],
        pickable=True,
    )
    # B 点（红色）
    b_layer = pdk.Layer(
        "ScatterplotLayer",
        data=pd.DataFrame([{"lat": b_lat_wgs, "lon": b_lon_wgs}]),
        get_position=["lon", "lat"],
        get_radius=8,
        get_color=[255, 0, 0, 200],
        pickable=True,
    )
    # 航线段
    path_df = pd.DataFrame([
        {"lat": a_lat_wgs, "lon": a_lon_wgs},
        {"lat": b_lat_wgs, "lon": b_lon_wgs},
    ])
    path_layer = pdk.Layer(
        "PathLayer",
        data=pd.DataFrame([{"path": [list(path_df.itertuples(index=False, name=None))]}]),
        get_path="path",
        get_width=3,
        get_color=[0, 128, 255],
        width_scale=1,
        pickable=False,
    )
    # 障碍物（柱状图，3D 效果）
    obs_df = pd.DataFrame(obstacles)
    obstacle_layer = pdk.Layer(
        "ColumnLayer",
        data=obs_df,
        get_position=["lon", "lat"],
        get_elevation="height",
        elevation_scale=1,
        radius=5,
        get_fill_color=[255, 165, 0, 180],  # 橙色
        pickable=True,
        auto_highlight=True,
    )

    # 初始视角：计算中心点
    center_lat = (a_lat_wgs + b_lat_wgs) / 2
    center_lon = (a_lon_wgs + b_lon_wgs) / 2
    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=17,
        pitch=50,  # 倾斜角度，体现3D
        bearing=0,
    )

    # 渲染地图
    st.pydeck_chart(
        pdk.Deck(
            layers=[obstacle_layer, path_layer, a_layer, b_layer],
            initial_view_state=view_state,
            tooltip={"text": "高度: {height}m" if "height" in obs_df.columns else "坐标"},
            map_style="mapbox://styles/mapbox/light-v10",
        )
    )

    st.caption(f"当前输入坐标系：{coord_system}  |  地图使用 WGS-84 坐标系")
    st.info("🟢 A 点 (起点)   🔴 B 点 (终点)   🟠 橙色柱体 = 障碍物")

# ==================== 飞行监控页面（心跳） ====================
elif page == "飞行监控":
    # ---- 初始化 session_state（心跳相关） ----
    if 'records' not in st.session_state:
        st.session_state.records = deque(maxlen=200)
        st.session_state.status = "未开始"
        st.session_state.last_success_time = None
        st.session_state.running = False
        st.session_state.seq = 0
        st.session_state.last_gen_time = None

    st.title("📡 飞行监控 — 心跳包状态")

    # ---- 心跳生成逻辑（无线程，依赖自动刷新） ----
    if st.session_state.running:
        now = datetime.now()
        if (st.session_state.last_gen_time is None or
            (now - st.session_state.last_gen_time).total_seconds() >= 1.0):
            st.session_state.last_gen_time = now
            st.session_state.seq += 1
            send_time = now
            time_str = send_time.strftime("%H:%M:%S")

            if random.random() < 0.9:
                recv_time = send_time
                recv_str = recv_time.strftime("%H:%M:%S")
                status = "成功"
            else:
                recv_time = None
                recv_str = "-"
                status = "丢包"

            record = {
                "序号": st.session_state.seq,
                "发送时间": time_str,
                "完整时间": send_time,
                "接收状态": status,
                "接收时间": recv_str
            }
            st.session_state.records.append(record)
            if recv_time is not None:
                st.session_state.last_success_time = recv_time

        # 超时判断
        if st.session_state.last_success_time is None:
            st.session_state.status = "连接超时"
        else:
            elapsed = (now - st.session_state.last_success_time).total_seconds()
            st.session_state.status = "连接超时" if elapsed > 3 else "正常"

    # ---- 控制按钮 ----
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 4])
    with col_btn1:
        if st.button("▶️ 开始模拟", use_container_width=True,
                     disabled=st.session_state.running):
            st.session_state.running = True
            st.session_state.seq = 0
            st.session_state.records.clear()
            st.session_state.last_success_time = None
            st.session_state.status = "正常"
            st.session_state.last_gen_time = None
            st.rerun()
    with col_btn2:
        if st.button("⏹️ 停止模拟", use_container_width=True,
                     disabled=not st.session_state.running):
            st.session_state.running = False
            st.session_state.status = "已停止"
            st.rerun()
    with col_btn3:
        if st.session_state.running:
            st.info("🟢 模拟运行中...")
        else:
            st.warning("⚪ 模拟已停止" if st.session_state.status == "已停止" else "⚪ 点击开始按钮启动模拟")

    # ---- 状态卡片 ----
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    records_list = list(st.session_state.records)
    current_status = st.session_state.status

    with col1:
        if current_status == "正常":
            st.success("🔵 连接状态：正常")
        elif current_status == "连接超时":
            st.error("🔴 连接状态：连接超时")
        elif current_status == "已停止":
            st.warning("⚪ 连接状态：已停止")
        else:
            st.info("⚪ 连接状态：未开始")
    with col2:
        st.metric("📊 总记录数", len(records_list))
    with col3:
        success_count = sum(1 for r in records_list if r["接收状态"] == "成功")
        st.metric("✅ 成功接收", success_count)
    with col4:
        fail_count = sum(1 for r in records_list if r["接收状态"] == "丢包")
        st.metric("❌ 丢包次数", fail_count)

    # ---- 数据表格 ----
    st.markdown("---")
    st.subheader("📋 心跳数据列表")
    if records_list:
        df = pd.DataFrame(records_list)
        df_display = df[["序号", "发送时间", "接收状态", "接收时间"]].iloc[::-1]
        st.dataframe(df_display, use_container_width=True, height=300)
    else:
        st.info("💡 暂无心跳记录，请点击「开始模拟」按钮")

    # ---- 趋势图 ----
    st.markdown("---")
    st.subheader("📈 心跳状态趋势（最近100条）")
    if records_list:
        recent = records_list[-100:]
        chart_data = pd.DataFrame({
            "序号": [r["序号"] for r in recent],
            "状态值": [1 if r["接收状态"] == "成功" else 0 for r in recent],
            "发送时间": [r["发送时间"] for r in recent]
        })
        st.line_chart(chart_data, x="序号", y="状态值", use_container_width=True)
        st.markdown("🟢 **1** = 成功   🔴 **0** = 丢包")
        total = len(recent)
        success = sum(1 for r in recent if r["接收状态"] == "成功")
        fail = total - success
        success_rate = (success / total * 100) if total > 0 else 0
        st.progress(success_rate / 100, text=f"最近 {total} 条成功率：{success_rate:.1f}%")
    else:
        st.info("💡 暂无数据")

    st.markdown("---")
    st.caption("💡 切换到「航线规划」可查看地图")

    # 自动刷新（仅模拟运行时）
    if st.session_state.running:
        time.sleep(1)
        st.rerun()