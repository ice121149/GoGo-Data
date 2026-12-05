import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import (ACTION_TH, DIR_TH, LEVEL_ORDER, LEVEL_TH, PERIOD, action_key, deck, dots, download, end_labels,
                  header, hex_rgb, load_cameras, map_picker, pal, read_csv, road_th, style_fig, time_axis, tod_dt, view)

p = pal()
prof = read_csv("10_a1/a1_profile.csv")
win = read_csv("10_a1/a1_windows.csv")
pairs_df = read_csv("10_a1/a1_sanity.csv")
two = read_csv("10_a1/a1_twoway.csv")
cams = load_cameras().set_index("cam_region")

win["level"] = win["action_level"].map(action_key)
pairs_df["road_th"] = pairs_df["in_cam"].map(road_th)
pairs_df["name"] = pairs_df["pair_id"] + " · " + pairs_df["road_th"]
name_of = pairs_df.set_index("pair_id")["name"]
win["คู่"] = win["pair_id"].map(name_of)
win["ระดับ"] = win["level"].map(LEVEL_TH)
win["ทิศที่หนาแน่น"] = win["lane_to"].map(DIR_TH)
n = win["level"].value_counts()
med = win[win["level"] == "medium"]

header(
    "ไม่มีถนนคู่ใดผ่านเกณฑ์ผันช่องจราจร — ถนนเจริญนครและพระราม 5 ขาออกช่วงบ่ายควรปรับรอบสัญญาณไฟหรือวางเจ้าหน้าที่",
    f"เปรียบเทียบความหนาแน่นขาเข้ากับขาออกของถนนเดียวกัน 9 คู่ · ค่ากลางวันธรรมดา 5 วัน ราย 10 นาที · {PERIOD}",
)

# ── เกณฑ์ ────────────────────────────────────────────────
st.subheader("เกณฑ์การจัดระดับ")
crit = pd.DataFrame({
    "ระดับ": [LEVEL_TH[l] for l in LEVEL_ORDER],
    "เกณฑ์": [
        "ฝั่งหนาแน่น ≥ 0.7 และฝั่งว่าง ≤ 0.4 ต่อเนื่อง ≥ 30 นาที เกิดซ้ำ ≥ 4 ใน 5 วัน และเป็นถนนสองทางที่มี ≥ 3 ช่องต่อทิศ",
        "ฝั่งหนาแน่น ≥ 0.6 และฝั่งว่าง ≤ 0.45 ต่อเนื่อง ≥ 30 นาที เกิดซ้ำ ≥ 3 ใน 5 วัน",
        "ฝั่งหนึ่งหนาแน่นกว่าอีกฝั่ง ≥ 2 เท่า ในช่วง 30 นาที (และฝั่งที่แน่น ≥ 0.3)",
    ],
    "ข้อเสนอ": [ACTION_TH[l] for l in LEVEL_ORDER],
    "ช่วงเวลาที่พบ": [int(n.get(l, 0)) for l in LEVEL_ORDER],
})
# ตาราง markdown ให้ข้อความเกณฑ์ขึ้นบรรทัดใหม่ได้ (st.dataframe ตัดท้าย)
hdr = "| " + " | ".join(crit.columns) + " |\n|---|---|---|---:|\n"
body = "\n".join(f"| **{r['ระดับ']}** | {r['เกณฑ์']} | {r['ข้อเสนอ']} | **{r['ช่วงเวลาที่พบ']}** |" for _, r in crit.iterrows())
st.markdown(hdr + body)

# ── timeline ─────────────────────────────────────────────
st.subheader("ช่วงเวลาที่ขาเข้าและขาออกแน่นไม่เท่ากัน — สีส้มคือจุดที่ควรจัดการ")


def _period(hhmm: str) -> str:
    h = int(hhmm[:2])
    return "ช่วงเช้า" if h < 12 else ("ช่วงบ่าย" if h < 17 else "ช่วงเย็น")


# ชื่อแถว: คู่ที่มีระดับกลางบอกทิศที่แน่นกว่าและช่วงเวลา (แทนป้ายบนแถบ)
row_label = name_of.copy()
for pid_, g in med.groupby("pair_id"):
    dirs = "/".join(dict.fromkeys(g["ทิศที่หนาแน่น"]))
    pers = "/".join(dict.fromkeys(g["start"].map(_period)))
    row_label[pid_] = f"{name_of[pid_]} — <b>{dirs}แน่นกว่า{pers}</b>"

t = win.copy()
t["แถว"] = t["pair_id"].map(row_label)
t["s"], t["e"] = tod_dt(t["start"]).values, tod_dt(t["end"]).values
t["ratio"] = t["med_dense"] / t["med_free"].where(t["med_free"] > 0)
t["ratio_txt"] = t["ratio"].map(lambda v: f"{v:.1f} เท่า" if pd.notna(v) else "มาก (อีกฝั่งแทบไม่มีรถ)")
t["order"] = t["level"].map({"low": 0, "medium": 1, "high": 2})
t = t.sort_values("order")
cmap = {LEVEL_TH[l]: p[l] for l in LEVEL_ORDER}
fig = px.timeline(t, x_start="s", x_end="e", y="แถว", color="ระดับ", color_discrete_map=cmap,
                  category_orders={"แถว": [row_label[x] for x in pairs_df["pair_id"]],
                                   "ระดับ": [LEVEL_TH[l] for l in LEVEL_ORDER[::-1]]},
                  custom_data=["ทิศที่หนาแน่น", "start", "end", "ratio_txt", "days_max"])
fig.update_traces(hovertemplate="%{customdata[1]}–%{customdata[2]} น.<br>"
                                "<b>%{customdata[0]}แน่นกว่าอีกฝั่ง %{customdata[3]}</b><br>"
                                "เกิด %{customdata[4]} จาก 5 วันธรรมดา<extra>ระดับ%{fullData.name}</extra>",
                  marker_line_width=0)
fig.for_each_trace(lambda tr: tr.update(opacity=0.6) if tr.name == LEVEL_TH["low"] else None)
time_axis(fig)
fig.update_yaxes(title=None, autorange="reversed")
st.plotly_chart(style_fig(fig, 400, show_legend=True, legend=dict(orientation="h", y=1.08, title=None, traceorder="reversed")))
st.caption("แต่ละแถบ = ช่วงเวลาที่ฝั่งหนึ่งแน่นกว่าอีกฝั่ง · ส้ม = เกิดบ่อย ควรปรับไฟ/ส่งเจ้าหน้าที่ · เทา = เกิดไม่บ่อย · ชี้ที่แถบเพื่อดูรายละเอียด")

# ── รายคู่ ───────────────────────────────────────────────
st.subheader("ความหนาแน่นขาเข้าเทียบขาออก รายคู่")
best = win.groupby("pair_id")["level"].agg(lambda s: min(s, key=LEVEL_ORDER.index))
rows = []
for _, r in pairs_df.iterrows():
    for side, cr in (("in", r["in_cam"]), ("out", r["out_cam"])):
        if cr in cams.index:
            lv = best.get(r["pair_id"], "low")
            rows.append(dict(pair_id=r["pair_id"], name=r["name"], side=DIR_TH[side], cam=cr,
                             lon=cams.loc[cr, "lon"], lat=cams.loc[cr, "lat"], lv=LEVEL_TH[lv],
                             color=hex_rgb(p[lv])))
pts = pd.DataFrame(rows)
if st.session_state.get("pair_sel") not in list(pairs_df["pair_id"]):
    st.session_state["pair_sel"] = "P6"

left, right = st.columns([2, 3])
with left:
    st.pydeck_chart(deck([dots(pts, "pairs", radius=320, min_px=6)],
                         "<b>{name}</b><br/>{side} · กล้อง {cam}<br/>ระดับสูงสุด: {lv}", view(13.78, 100.54, 10.5)),
                    height=420, key="map_pairs", on_select=map_picker("map_pairs", "pairs", "pair_id", "pair_sel"),
                    selection_mode="single-object")
    st.caption("สีส้ม = คู่ที่มีช่วงระดับกลาง · คลิกจุดเพื่อเลือกคู่")
with right:
    pid = st.selectbox("คู่กล้อง", list(pairs_df["pair_id"]), key="pair_sel", format_func=lambda x: name_of[x])
    pp = prof[(prof["pair_id"] == pid) & (prof["day_type"] == "weekday")]
    x = tod_dt(pp["tod"])
    f2 = go.Figure()
    for _, r in win[(win["pair_id"] == pid)].iterrows():
        x0, x1 = tod_dt([r["start"], r["end"]])
        f2.add_vrect(x0=x0, x1=x1, fillcolor=p[r["level"]], opacity=0.28 if r["level"] != "low" else 0.18, line_width=0)
    for col, nm, color in (("density_in", "ขาเข้า", p["s1"]), ("density_out", "ขาออก", p["s2"])):
        f2.add_trace(go.Scatter(x=x, y=pp[col], mode="lines", line=dict(color=color, width=2.3), name=nm,
                                hovertemplate=nm + " %{y:.2f}<extra></extra>"))
    end_labels(f2, x.iloc[-1], [(pp["density_in"].iloc[-1], "ขาเข้า", p["s1"]), (pp["density_out"].iloc[-1], "ขาออก", p["s2"])])
    time_axis(f2)
    f2.update_yaxes(title="ความหนาแน่น (ค่ากลาง)", range=[0, 1.05])
    f2.update_layout(hovermode="x unified")
    st.plotly_chart(style_fig(f2, 360, margin=dict(l=10, r=70, t=10, b=10)))
    if pid in ("P8", "P8b"):
        st.caption("P8 ใช้กล้อง 233 ตัวเดียวกันทั้งสองทิศ · P8b ใช้กล้อง 233 (ขาเข้า) คู่กับกล้อง 1063 (ขาออก) เพื่อตรวจซ้ำ")

with st.expander("ข้อมูลและวิธีคำนวณ"):
    st.markdown(
        "- ความไม่สมดุล = log₂(ความหนาแน่นขาเข้า ÷ ขาออก) · ≥ 1 หมายถึงฝั่งหนึ่งหนาแน่นกว่า ≥ 2 เท่า\n"
        "- ระดับต่ำหาจากค่ากลางของวันธรรมดา 5 วัน แบ่งเป็นช่วง 30 นาที · คอลัมน์ “วันที่เกิดซ้ำสูงสุด” = จำนวนวันที่ช่วงนั้นผ่านเกณฑ์เองรายวัน\n"
        "- ถนนที่เข้าเกณฑ์ผันช่อง (eligible) = ถนนสองทางที่มี ≥ 3 ช่องต่อทิศ ตามจำนวนช่องจาก OpenStreetMap"
    )
    cols = ["คู่", "road_class", "ทิศที่หนาแน่น", "start", "end", "med_dense", "med_free", "imb_mean", "days_max", "n_days", "ระดับ"]
    st.dataframe(win.sort_values(["pair_id", "start"])[cols], hide_index=True, column_config={
        "start": "เริ่ม", "end": "สิ้นสุด", "road_class": "ประเภทถนน",
        "med_dense": st.column_config.NumberColumn("ฝั่งแน่น", format="%.2f"),
        "med_free": st.column_config.NumberColumn("ฝั่งว่าง", format="%.2f"),
        "imb_mean": st.column_config.NumberColumn("ความไม่สมดุล", format="%.2f"),
        "days_max": "วันที่เกิดซ้ำสูงสุด", "n_days": "จำนวนวัน"})
    download(win, "a1_windows.csv")
    st.markdown("**กล้องที่เห็นสองทิศอีก 13 จุด** (ยังไม่ได้ระบุว่าทิศใดเป็นขาเข้า จึงแสดงเป็นทิศเข้าหา/ออกจากกล้อง)")
    st.dataframe(two[["camera_id", "road", "road_class", "n_windows_full", "windows", "n_windows_imbalance"]], hide_index=True,
                 column_config={"n_windows_full": "ช่วงผ่านเกณฑ์เต็ม", "windows": "ช่วงเวลา",
                                "n_windows_imbalance": "ช่วงไม่สมดุล 2 เท่า"})
    download(two, "a1_twoway.csv")
