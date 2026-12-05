import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import (PERIOD, cam_label, deck, dots, download, forest, header, hex_rgb, kpi, load_cameras, pal, read_csv,
                  style_fig, view)

p = pal()
tests = read_csv("11_a2/a2_tests.csv")
dcam = read_csv("11_a2/a2_delta_by_camera.csv")
lag = read_csv("11_a2/a2_lag.csv")
for b in ("rankable", "same_sign_all"):
    dcam[b] = dcam[b].astype(str).eq("True")
cams = load_cameras().set_index("cam_region")
dcam["road_th"] = dcam["cam_region"].map(cams["road_name"]).fillna(dcam["road"])
dcam["label"] = [cam_label(r, cr.split("/")[1], cr.split("/")[0]) for r, cr in zip(dcam["road_th"], dcam["cam_region"])]

w = tests[tests["test"] == "wilcoxon_delta"].set_index("variant")
raw = w.loc["raw"]
top = dcam[dcam["rankable"]].nlargest(10, "delta_raw")


def fp(x):
    return "< 0.001" if x < 0.001 else f"{x:.2f}"


header(
    "ฝนไม่ได้ทำให้การจราจรทั้งเมืองหนาแน่นขึ้น แต่มี 10 จุดที่หนาแน่นขึ้นชัดเจนเมื่อฝนตก",
    f"เทียบความหนาแน่นช่วงฝนตก (สถานีวัดฝน กทม. ที่ใกล้กล้องที่สุด) กับช่วงไม่มีฝนของกล้อง ชั่วโมง และประเภทวันเดียวกัน · {PERIOD}",
)

k1, k2, k3 = st.columns(3)
kpi(k1, "ส่วนต่างเฉลี่ยทั้งเมือง", f"{raw['mean']:+.3f}", f"95% CI [{raw['ci_lo']:+.3f}, {raw['ci_hi']:+.3f}] · p = {fp(raw['p'])}")
kpi(k2, "จุดที่หนาแน่นขึ้นเมื่อฝนตก", f"{raw['share_pos']:.0%}", f"จาก {int(raw['n'])} จุด — ใกล้เคียงครึ่งหนึ่ง")
kpi(k3, "10 จุดที่อ่อนไหวที่สุด", f"{top['delta_raw'].min():+.2f} ถึง {top['delta_raw'].max():+.2f}",
    "ทิศทางเดียวกันทุกวิธีคำนวณ")

# ── forest ───────────────────────────────────────────────
st.subheader("ส่วนต่างความหนาแน่น (ฝนตก − ไม่มีฝน) ทั้งเมือง ตามวิธีคำนวณ")
lab = {"raw": "วิธีหลัก (ข้อมูลตรงจากกล้อง)", "k_adjusted": "ปรับด้วยอัตราตรวจจับของ YOLO", "day_only": "เฉพาะกลางวัน",
       "open_meteo": "อ้างอิง: ฝนจาก Open-Meteo"}
fd = w.loc[list(lab)].reset_index()
fd["name"] = fd["variant"].map(lab)
st.plotly_chart(forest(fd, "name", "mean", "ci_lo", "ci_hi", "ส่วนต่างความหนาแน่นเฉลี่ย (จุดและ 95% CI)", 260))
st.caption("ช่วงที่คร่อมเส้น 0 (สีเทา) = ไม่ต่างจากไม่มีฝน · Open-Meteo เป็นข้อมูลแบบ grid ที่ระบุว่าฝนตก ~66% ของช่วงเวลา "
           "ซึ่งเกินจริง จึงใช้เป็นข้อมูลอ้างอิงเท่านั้น")

# ── 10 จุด ───────────────────────────────────────────────
st.subheader("10 จุดที่หนาแน่นขึ้นมากที่สุดเมื่อฝนตก")
left, right = st.columns([2, 3])
with left:
    t = top.sort_values("delta_raw")
    f2 = go.Figure(go.Bar(x=t["delta_raw"], y=t["label"], orientation="h", marker_color=p["pos"],
                          text=t["delta_raw"].map("{:+.2f}".format), textposition="outside", cliponaxis=False,
                          customdata=t[["n_rain"]], hovertemplate="%{y}<br>ส่วนต่าง %{x:+.3f}<br>ช่วงฝนตก %{customdata[0]:.0f} ช่วง<extra></extra>"))
    f2.update_xaxes(title="ส่วนต่างความหนาแน่น", range=[0, t["delta_raw"].max() * 1.25], showgrid=False)
    f2.update_yaxes(title=None)
    st.plotly_chart(style_fig(f2, 430, margin=dict(l=10, r=30, t=10, b=10)))
with right:
    mp = dcam.dropna(subset=["delta_raw", "lat"]).copy()
    is_top = mp["cam_region"].isin(top["cam_region"])
    mp["color"] = [hex_rgb(p["pos"]) if s else p["map_muted"] for s in is_top]
    mp["r"] = [420 if s else 180 for s in is_top]
    mp["d_txt"] = mp["delta_raw"].map("{:+.3f}".format)
    mp["n_rain"] = mp["n_rain"].fillna(0).astype(int)
    mp = pd.concat([mp[~is_top], mp[is_top]])
    layer = dots(mp[["cam_region", "road_th", "label", "lon", "lat", "color", "r", "d_txt", "n_rain"]], "rain", radius_col="r")
    st.pydeck_chart(deck([layer], "<b>{label}</b><br/>ส่วนต่าง {d_txt}<br/>ช่วงฝนตก {n_rain} ช่วง", view(zoom=10.2)),
                    height=430)
    st.caption("สีแดง = 10 จุดที่อ่อนไหวต่อฝนที่สุด · สีเทา = จุดอื่น")

with st.expander("หลังฝนหยุด การจราจรกลับสู่ปกติเร็วเพียงใด"):
    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=pd.concat([lag["rel_h"], lag["rel_h"][::-1]]), y=pd.concat([lag["hi"], lag["lo"][::-1]]),
                            fill="toself", fillcolor="rgba(128,128,128,0.18)", line=dict(width=0), hoverinfo="skip"))
    f3.add_trace(go.Scatter(x=lag["rel_h"], y=lag["d_raw"], mode="lines+markers", line=dict(color=p["s1"], width=2.3),
                            hovertemplate="%{x:+.2f} ชม. · ส่วนต่าง %{y:+.3f}<extra></extra>"))
    f3.add_hline(y=0, line_color=p["ink2"], line_width=1)
    f3.add_vline(x=0, line_dash="dot", line_color=p["ink2"], annotation_text="ฝนหยุด")
    f3.update_xaxes(title="ชั่วโมงนับจากฝนหยุด")
    f3.update_yaxes(title="ส่วนต่างความหนาแน่นเฉลี่ย")
    st.plotly_chart(style_fig(f3, 300))
    st.caption("230 เหตุการณ์ฝนหยุด · ส่วนต่างอยู่ในช่วงความเชื่อมั่นที่คร่อม 0 ตั้งแต่ +0.17 ชม. → ไม่พบการจราจรค้างหลังฝนหยุด")

with st.expander("ข้อมูลและวิธีคำนวณ"):
    st.markdown(
        "- ฝนตก = ชั่วโมงที่สถานีวัดฝน กทม. (BMA Rain) ที่ใกล้กล้องที่สุดวัดฝนได้ · รวม 7,036 ช่วง 10 นาที\n"
        "- ค่าฐาน = ค่ากลางของช่วงที่ไม่มีฝน และไม่มีฝนใน 3 ชั่วโมงก่อนหน้า ของกล้อง ชั่วโมง และประเภทวันเดียวกัน\n"
        "- ทดสอบทั้งเมืองด้วย Wilcoxon signed-rank · จัดอันดับเฉพาะจุดที่มีฝน ≥ 3 ชั่วโมง (101 จุด)\n"
        "- ข้อจำกัด: ฝนตก 5 จาก 7 วัน และตกเกือบทุกจุดในวันหยุด 29–30 ส.ค. · YOLO ตรวจพบรถช่วงฝนน้อยกว่าช่วงแห้งเล็กน้อย "
        "(วิธีปรับด้วยอัตราตรวจจับชดเชยส่วนนี้แล้ว) · ภาพนิ่งวัดความหนาแน่น ไม่ได้วัดความเร็ว"
    )
    st.dataframe(tests, hide_index=True)
    download(tests, "a2_tests.csv", "ดาวน์โหลดผลทดสอบ (CSV)")
    download(dcam.drop(columns=["label"]), "a2_delta_by_camera.csv", "ดาวน์โหลดส่วนต่างรายจุด (CSV)")
