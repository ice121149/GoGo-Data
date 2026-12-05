"""Loader + helper กลางของ dashboard Bangkok Pulse

- ทุกไฟล์อ่านจาก step1/output (ผลของ script 01–13) · cache ด้วย st.cache_data
- camera_id แปลงเป็น str ทุกตารางเพื่อ join กันได้
- สีมาจากชุดสีที่ผ่านการตรวจตาบอดสี แยกค่าตามธีมสว่าง / มืด (เลือกจาก st.context.theme)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "step1" / "output"
IMG_DIR = ROOT / "cctv_images"

PERIOD = "25–31 ส.ค. 2026"
SOURCES = ("ภาพ CCTV กรุงเทพมหานคร (BMA Traffic) · ฝน: BMA Rain (สถานีวัดฝน กทม.) และ Open-Meteo · "
           "ถนนและสถานที่: OpenStreetMap · เรื่องร้องเรียน: Traffy Fondue")

# ── ป้ายภาษาไทย ─────────────────────────────────────────────
DAY_TH = {"weekday": "วันธรรมดา", "weekend": "วันหยุด"}
RAIN_TH = {"dry": "ไม่มีฝน", "light": "ฝนเล็กน้อย", "moderate_heavy": "ฝนปานกลาง–หนัก"}
REGION_TH = {"road": "ถนน", "junction": "ทางแยก", "toward": "ทิศเข้าหากล้อง", "away": "ทิศออกจากกล้อง"}
DIR_TH = {"in": "ขาเข้า", "out": "ขาออก"}
CLUSTER_ORDER = ["midday-plateau", "PM-build", "AM-peak", "PM-sharp"]
CLUSTER_TH = {
    "midday-plateau": "แน่นตลอดวัน",
    "PM-build": "ค่อย ๆ แน่นจนถึงเย็น",
    "AM-peak": "แน่นช่วงเช้า",
    "PM-sharp": "แน่นช่วงเย็นชัดเจน",
}
LEVEL_ORDER = ["high", "medium", "low"]
LEVEL_TH = {"high": "สูง", "medium": "กลาง", "low": "ต่ำ"}
ACTION_TH = {"high": "พิจารณาผันช่องจราจร", "medium": "ปรับรอบสัญญาณไฟ / วางเจ้าหน้าที่", "low": "เฝ้าติดตาม"}
BANDS = {  # ช่วงเวลาตาม time_band ใน fact_traffic
    "am_peak": ("เช้า", "06:30–09:00"),
    "midday": ("กลางวัน", "09:00–15:30"),
    "pm_peak": ("เย็น", "15:30–19:30"),
    "evening": ("ค่ำ", "19:30–21:00"),
}

# ── สี (ค่าสว่าง, ค่ามืด) ────────────────────────────────────
_PAL = {
    "light": dict(
        s1="#257de0", s2="#f47230", s3="#00b894", s4="#f2a600",
        neg="#2370cd", pos="#dc3c3d", mid="#efefef",
        high="#dc3c3d", medium="#f18a59", low="#b8b8b8",
        muted="#b8b8b8", muted_line="rgba(120,120,120,0.22)", ink2="#666666", grid="#e7e7e7",
        ramp=["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        map_muted=[150, 150, 150, 150], tip_bg="#ffffff", tip_fg="#191919",
    ),
    "dark": dict(
        s1="#338ced", s2="#e76624", s3="#00a888", s4="#d28e05",
        neg="#338ced", pos="#eb6263", mid="#383838",
        high="#eb6263", medium="#f18a59", low="#5c5c5c",
        muted="#5c5c5c", muted_line="rgba(200,200,200,0.18)", ink2="#9c9c9c", grid="#303030",
        ramp=["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        map_muted=[110, 110, 110, 160], tip_bg="#262626", tip_fg="#efefef",
    ),
}


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def pal() -> dict:
    return _PAL["dark" if is_dark() else "light"]


def cluster_color(c: str) -> str:
    p = pal()
    return {"midday-plateau": p["s1"], "PM-build": p["s2"], "AM-peak": p["s3"], "PM-sharp": p["s4"]}[c]


def hex_rgb(h: str, a: int = 230) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [a]


def ramp_rgb(v: float, vmax: float = 1.0) -> list[int]:
    """ค่า 0..vmax → สีน้ำเงินเฉดเดียว (อ่อน = น้อย · เข้ม = มาก บนธีมสว่าง)"""
    steps = pal()["ramp"]
    if v is None or np.isnan(v):
        return pal()["map_muted"]
    t = float(np.clip(v / vmax, 0, 1)) * (len(steps) - 1)
    i = min(int(t), len(steps) - 2)
    a, b = hex_rgb(steps[i]), hex_rgb(steps[i + 1])
    f = t - i
    return [int(a[k] + f * (b[k] - a[k])) for k in range(3)] + [235]


# ── โครงหน้า ────────────────────────────────────────────────
def header(title: str, scope: str):
    st.header(title)
    st.caption(scope)


def kpi(col, label, value, sub=None):
    col.metric(label, value)
    if sub:
        col.caption(sub)


def download(df: pd.DataFrame, name: str, label: str = "ดาวน์โหลดข้อมูล (CSV)"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"), file_name=name,
                       mime="text/csv", key=f"dl_{name}")


def tod_dt(s):
    """'07:30' → datetime บนวันสมมติ ใช้วางแกน x แบบเวลา"""
    return pd.to_datetime("2026-01-01 " + pd.Series(s).astype(str))


def action_key(s: str) -> str:
    return str(s).split(":")[0].strip()


def style_fig(fig: go.Figure, height: int = 380, show_legend: bool = False, **kw) -> go.Figure:
    layout = dict(height=height, margin=dict(l=10, r=10, t=30, b=10), showlegend=show_legend,
                  hoverlabel=dict(font_size=14), font=dict(size=14))
    layout.update(kw)
    fig.update_layout(**layout)
    # ธีมของ Streamlit กำหนดขนาดตัวอักษรแกนไว้เอง → ตั้งตรงที่แกนให้อ่านได้ตอนฉายจอ
    fig.update_xaxes(tickfont_size=13, title_font_size=14)
    fig.update_yaxes(tickfont_size=13, title_font_size=14)
    fig.update_annotations(font_size=13)
    return fig


def time_axis(fig: go.Figure, **kw):
    kw.setdefault("range", [pd.Timestamp("2026-01-01 05:50"), pd.Timestamp("2026-01-01 21:00")])
    fig.update_xaxes(tickformat="%H:%M", dtick=2 * 3600 * 1000, title=None, **kw)


def end_labels(fig: go.Figure, x, items: list[tuple[float, str, str]], gap: float = 0.09):
    """ป้ายชื่อเส้นที่ปลายเส้น (แทน legend) · items = [(y, ข้อความ, สี)] · ดันป้ายที่ใกล้กันให้ห่าง ≥ gap"""
    items = sorted([it for it in items if pd.notna(it[0])], key=lambda t: t[0])
    ys = [it[0] for it in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (y0, text, color), y in zip(items, ys):
        fig.add_annotation(x=x, y=y, text=f"<b>{text}</b>", showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=color, size=13))


def forest(df: pd.DataFrame, label: str, est: str, lo: str, hi: str, xlab: str, height: int = 300,
           color_col: str | None = None) -> go.Figure:
    """จุด + ช่วงความเชื่อมั่น เทียบเส้น 0 · ช่วงที่ไม่คร่อม 0 = สีเน้น ที่คร่อม 0 = สีเทา"""
    p = pal()
    d = df.iloc[::-1].reset_index(drop=True)
    sig = (d[lo] > 0) | (d[hi] < 0)
    cols = d[color_col].tolist() if color_col else [p["pos"] if s else p["muted"] for s in sig]
    fig = go.Figure()
    fig.add_vline(x=0, line_color=p["ink2"], line_width=1)
    fig.add_trace(go.Scatter(
        x=d[est], y=d[label], mode="markers",
        marker=dict(size=12, color=cols, line=dict(width=2, color=p["mid"])),
        error_x=dict(type="data", symmetric=False, array=d[hi] - d[est], arrayminus=d[est] - d[lo],
                     thickness=2.5, width=0, color=p["ink2"]),
        customdata=np.stack([d[lo], d[hi]], axis=1),
        hovertemplate="%{y}<br>ค่าประมาณ %{x:+.3f}<br>95% CI [%{customdata[0]:+.3f}, %{customdata[1]:+.3f}]<extra></extra>",
    ))
    fig.update_xaxes(title=xlab, zeroline=False)
    fig.update_yaxes(title=None)
    return style_fig(fig, height)


# ── แผนที่ 2D ──────────────────────────────────────────────
def view(lat=13.76, lon=100.53, zoom=10.4):
    return pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=0, bearing=0)


def deck(layers, tooltip_html: str, v: pdk.ViewState | None = None) -> pdk.Deck:
    p = pal()
    return pdk.Deck(
        layers=layers, initial_view_state=v or view(), map_provider="carto", map_style=p["map_style"],
        tooltip={"html": tooltip_html,
                 "style": {"backgroundColor": p["tip_bg"], "color": p["tip_fg"], "fontSize": "13px",
                           "border": "1px solid rgba(128,128,128,0.3)"}},
    )


def dots(df: pd.DataFrame, layer_id: str, radius: int = 260, min_px: int = 4, max_px: int = 14,
         radius_col: str | None = None) -> pdk.Layer:
    return pdk.Layer(
        "ScatterplotLayer", data=df, id=layer_id, get_position="[lon, lat]", get_fill_color="color",
        get_radius=radius_col or radius, radius_min_pixels=min_px, radius_max_pixels=max_px,
        stroked=True, get_line_color=[255, 255, 255, 200] if not is_dark() else [25, 25, 25, 200],
        line_width_min_pixels=1, pickable=True, auto_highlight=True,
    )


def map_picker(state_key: str, layer_id: str, field: str, target_key: str):
    """callback: คลิกจุดบนแผนที่ → ตั้งค่า widget target_key"""
    def _cb():
        ev = st.session_state.get(state_key)
        objs = (ev or {}).get("selection", {}).get("objects", {}).get(layer_id, [])
        if objs:
            st.session_state[target_key] = objs[0][field]
    return _cb


def offset_positions(df: pd.DataFrame) -> pd.DataFrame:
    """กล้องเดียวกันมีหลาย region (toward/away) → เลื่อนจุดเล็กน้อยไม่ให้ทับกัน"""
    df = df.copy()
    n = df.groupby("camera_id")["camera_id"].transform("size")
    i = df.groupby("camera_id").cumcount()
    df["lon"] = df["lon"] + np.where(n > 1, (i - (n - 1) / 2) * 0.0012, 0)
    return df


# ── loaders ───────────────────────────────────────────────
@st.cache_data(show_spinner="กำลังโหลดข้อมูล …")
def load_fact() -> pd.DataFrame:
    cols = [
        "camera_id", "region", "direction", "pair_id", "slot", "date", "hour", "day_type", "time_band",
        "light", "has_image", "pcu", "density", "density_smooth", "bma_rain_level",
        "lat", "lon", "road_name", "road_name_en", "road_class",
    ]
    f = pd.read_parquet(OUT / "07_fact" / "fact_traffic.parquet", columns=cols)
    f["camera_id"] = f["camera_id"].astype(str)
    f["cam_region"] = f["camera_id"] + "/" + f["region"]
    f["tod"] = f["slot"].dt.strftime("%H:%M")
    f["date"] = f["date"].astype(str)
    return f


@st.cache_data
def load_clusters() -> pd.DataFrame:
    c = pd.read_csv(OUT / "12_a3" / "a3_clusters.csv")
    c["camera_id"] = c["camera_id"].astype(str)
    c["cluster_th"] = c["area_cluster"].map(CLUSTER_TH)
    th = load_fact().drop_duplicates("camera_id").set_index("camera_id")["road_name"]
    c["road"] = c["camera_id"].map(th).fillna(c["road"])  # ชื่อถนนภาษาไทยให้ตรงกับหน้าอื่น
    return c


@st.cache_data
def load_cameras() -> pd.DataFrame:
    """1 แถวต่อ cam_region พร้อมพิกัด ชื่อถนน และกลุ่มจาก A3"""
    f = load_fact()
    cams = (
        f.drop_duplicates("cam_region")[
            ["cam_region", "camera_id", "region", "direction", "pair_id", "lat", "lon",
             "road_name", "road_name_en", "road_class"]
        ]
        .merge(load_clusters()[["camera_id", "area_cluster", "cluster_th"]], on="camera_id", how="left")
        .reset_index(drop=True)
    )
    cams["region_th"] = cams["region"].map(REGION_TH).fillna(cams["region"])
    cams["label"] = [cam_label(r, g, c) for r, g, c in
                     zip(cams["road_name"].fillna(cams["road_name_en"]), cams["region"], cams["camera_id"])]
    return offset_positions(cams)


def cam_label(road: str, region: str, camera_id) -> str:
    """ชื่อกล้องภาษาไทยสำหรับคนอ่าน: ถนน · พื้นที่นับ (กล้อง N) · ไม่แสดงรหัส toward/junction"""
    part = "" if region == "road" else f" · {REGION_TH.get(region, region)}"
    return f"{road}{part} (กล้อง {camera_id})"


def road_th(cam_region: str) -> str:
    c = load_cameras().set_index("cam_region")
    return c["road_name"].get(cam_region, cam_region) if cam_region in c.index else cam_region


@st.cache_data
def read_csv(rel: str) -> pd.DataFrame:
    d = pd.read_csv(OUT / rel)
    if "camera_id" in d.columns:
        d["camera_id"] = d["camera_id"].astype(str)
    return d


@st.cache_data
def load_roi() -> dict:
    return json.loads((OUT / "05_roi" / "roi.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner="กำลังโหลดรายการภาพ …")
def load_processed() -> pd.DataFrame:
    p = pd.read_parquet(OUT / "04_detect" / "processed.parquet")
    p["camera_id"] = p["camera_id"].astype(str)
    p["date"] = p["slot"].dt.strftime("%Y-%m-%d")
    p["tod"] = p["slot"].dt.strftime("%H:%M")
    return p


@st.cache_data(show_spinner="กำลังโหลดผลตรวจจับของกล้องนี้ …", max_entries=8)
def load_detections(camera_id: str) -> pd.DataFrame:
    return pd.read_parquet(
        OUT / "04_detect" / "detections.parquet",
        columns=["path", "camera_id", "slot", "cls_name", "vehicle_group", "conf", "x1", "y1", "x2", "y2", "bx", "by"],
        filters=[("camera_id", "==", camera_id)],
    )


@st.cache_data
def city_profile() -> pd.DataFrame:
    """median density ทั้งเมืองราย 10 นาที แยกประเภทวัน (เฉลี่ยเคลื่อนที่ 30 นาที)"""
    f = load_fact()
    c = f.groupby(["day_type", "tod"])["density"].median().unstack(0)
    c = c.rolling(3, center=True, min_periods=1).mean()
    return c


def peak_of(day_type: str) -> tuple[str, float]:
    c = city_profile()[day_type]
    return c.idxmax(), float(c.max())
