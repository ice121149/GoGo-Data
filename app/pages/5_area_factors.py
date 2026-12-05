import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from data import PERIOD, download, forest, header, kpi, pal, read_csv, style_fig

p = pal()
a4 = read_csv("13_a4_a5/a4_by_camera.csv")
a4s = read_csv("13_a4_a5/a4_spearman.csv")
a5 = read_csv("13_a4_a5/a5_by_camera.csv")
a5s = read_csv("13_a4_a5/a5_spearman.csv")

A4 = {"delta_drop_off": "ช่วงส่งนักเรียนเช้า", "delta_pick_up": "ช่วงรับนักเรียนบ่าย", "delta_school": "ช่วงรับ–ส่งรวม",
      "delta_none": "นอกช่วงรับ–ส่ง", "school_minus_none": "ช่วงรับ–ส่ง ลบ นอกช่วง"}
A5 = {"traffy_road_500m": "หมวดถนน", "traffy_traffic_500m": "หมวดจราจร", "traffy_count_500m": "ทุกหมวด"}

r4 = a4s[a4s["subset"] == "dry_only"].copy()
r4["name"] = "A4 โรงเรียน · " + r4["delta"].map(A4)
r4["x"], r4["y"], r4["df"] = "n_school", r4["delta"], "a4"
r5 = a5s.copy()
r5["name"] = "A5 Traffy · " + r5["traffy"].map(A5)
r5["x"], r5["y"], r5["df"] = r5["traffy"], "peak_density", "a5"
rel = pd.concat([r4, r5], ignore_index=True)
rel["color"] = [p["s1"] if d == "a4" else p["s2"] for d in rel["df"]]

header(
    "จำนวนโรงเรียนและเรื่องร้องเรียน Traffy รอบกล้องไม่สัมพันธ์กับความหนาแน่นของการจราจร",
    f"สหสัมพันธ์ Spearman ระดับกล้อง (99 จุด) กับข้อมูลรัศมี 500 ม. · โรงเรียนจาก OpenStreetMap · Traffy Fondue เดือน ส.ค. 2026 · {PERIOD}",
)
k1, k2, k3 = st.columns(3)
kpi(k1, "ความสัมพันธ์ที่ทดสอบ", f"{len(rel)}", "A4 5 แบบ · A5 3 แบบ")
kpi(k2, "มีนัยสำคัญ (p < 0.05)", f"{int((rel['p'] < 0.05).sum())}", "ทุกช่วงความเชื่อมั่นคร่อม 0")
kpi(k3, "ρ สูงสุด", f"{rel['rho'].max():+.2f}", rel.loc[rel["rho"].idxmax(), "name"])

st.subheader("ค่าสหสัมพันธ์และช่วงความเชื่อมั่น 95%")
st.plotly_chart(forest(rel, "name", "rho", "ci_lo", "ci_hi", "Spearman ρ", 360, color_col="color"))
st.caption("สีน้ำเงิน = A4 โรงเรียน (ส่วนต่างวันธรรมดา − วันหยุด เฉพาะช่วงไม่มีฝน) · สีส้ม = A5 Traffy (ความหนาแน่นช่วงเร่งด่วนวันธรรมดา) · "
           "ทุกช่วงคร่อมเส้น 0 = ไม่พบความสัมพันธ์")

st.subheader("ดูรายกล้อง")
pick = st.selectbox("ความสัมพันธ์", rel.index, format_func=lambda i: rel.loc[i, "name"])
r = rel.loc[pick]
d = (a4 if r["df"] == "a4" else a5).dropna(subset=[r["x"], r["y"]])
fig = px.scatter(d, x=r["x"], y=r["y"], hover_data=["camera_id", "road"], opacity=0.85)
fig.update_traces(marker=dict(size=9, color=r["color"]))
if d[r["x"]].nunique() > 1:
    b, a = np.polyfit(d[r["x"]], d[r["y"]], 1)
    xs = np.linspace(d[r["x"]].min(), d[r["x"]].max(), 2)
    fig.add_scatter(x=xs, y=a + b * xs, mode="lines", line=dict(color=p["ink2"], dash="dash"), hoverinfo="skip")
fig.update_xaxes(title="จำนวนโรงเรียนในรัศมี 500 ม." if r["df"] == "a4" else "จำนวนเรื่องร้องเรียนในรัศมี 500 ม.")
fig.update_yaxes(title="ส่วนต่างความหนาแน่น วันธรรมดา − วันหยุด" if r["df"] == "a4" else "ความหนาแน่นช่วงเร่งด่วน")
st.plotly_chart(style_fig(fig, 380))
st.caption(f"ρ = {r['rho']:+.3f} · 95% CI [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] · p = {r['p']:.3f} · n = {int(r['n'])} กล้อง · เส้นประ = แนวโน้มเชิงเส้น")

with st.expander("ข้อมูลและวิธีคำนวณ"):
    st.markdown(
        "- A4: ส่วนต่างความหนาแน่นเฉลี่ยวันธรรมดา − วันหยุด ของแต่ละกล้อง ในช่วงรับ–ส่งนักเรียน เทียบกับจำนวนโรงเรียน · "
        "ใช้เฉพาะช่วงไม่มีฝนเป็นผลหลัก\n"
        "- A5: ความหนาแน่นเฉลี่ยช่วงเร่งด่วนเช้าและเย็นวันธรรมดา เทียบกับจำนวนเรื่องร้องเรียน Traffy\n"
        "- ช่วงความเชื่อมั่นจาก bootstrap 2,000 รอบ\n"
        "- ข้อจำกัด: วันหยุดมีเพียง 29–30 ส.ค. และมีฝนทั้ง 2 วัน · กล้องที่อยู่ใกล้กันใช้เรื่องร้องเรียนชุดเดียวกัน · "
        "Traffy สะท้อนพฤติกรรมการร้องเรียน ไม่ใช่สภาพจราจรโดยตรง"
    )
    st.dataframe(pd.concat([a4s.assign(analysis="A4"), a5s.assign(analysis="A5")]), hide_index=True)
    download(a4, "a4_by_camera.csv", "ดาวน์โหลด A4 รายกล้อง (CSV)")
    download(a5, "a5_by_camera.csv", "ดาวน์โหลด A5 รายกล้อง (CSV)")
