import plotly.graph_objects as go
import streamlit as st

from data import (BANDS, DAY_TH, PERIOD, city_profile, deck, dots, download, end_labels, header, kpi, load_cameras,
                  load_fact, map_picker, pal, peak_of, ramp_rgb, style_fig, time_axis, tod_dt, view)

p = pal()
fact = load_fact()
cams = load_cameras()
wd_t, wd_v = peak_of("weekday")
we_t, we_v = peak_of("weekend")

header(
    f"วันธรรมดาการจราจรหนาแน่นที่สุดราว {wd_t} น. ส่วนวันหยุดหนาแน่นที่สุดราว {we_t} น.",
    f"ค่ากลาง (median) ของความหนาแน่นทุกกล้อง ราย 10 นาที เฉลี่ยเคลื่อนที่ 30 นาที · วันธรรมดา 5 วัน วันหยุด 2 วัน · {PERIOD}",
)

prof = city_profile()
am_wd, am_we = prof.loc["08:00", "weekday"], prof.loc["08:00", "weekend"]
k1, k2, k3 = st.columns(3)
kpi(k1, f"สูงสุดวันธรรมดา ({wd_t} น.)", f"{wd_v:.2f}", "ความหนาแน่นค่ากลางทั้งเมือง")
kpi(k2, f"สูงสุดวันหยุด ({we_t} น.)", f"{we_v:.2f}", f"ต่ำกว่าวันธรรมดา {1 - we_v / wd_v:.0%}")
kpi(k3, "08:00 น. วันหยุดเทียบวันธรรมดา", f"{am_we / am_wd:.0%}", "วันหยุดช่วงเช้าเบาบางกว่าชัดเจน")

# ── กราฟหลัก ─────────────────────────────────────────────
fig = go.Figure()
x = tod_dt(prof.index)
for dt, color in (("weekday", p["s1"]), ("weekend", p["s2"])):
    fig.add_trace(go.Scatter(x=x, y=prof[dt], mode="lines", line=dict(color=color, width=2.5), name=DAY_TH[dt],
                             hovertemplate=DAY_TH[dt] + " %{y:.2f}<extra></extra>"))
    t, v = peak_of(dt)
    fig.add_trace(go.Scatter(x=tod_dt([t]), y=[v], mode="markers+text", marker=dict(size=10, color=color),
                             text=[f"สูงสุด {t} น."], textposition="top center", hoverinfo="skip"))
end_labels(fig, x.iloc[-1], [(prof[d].iloc[-1], DAY_TH[d], c) for d, c in (("weekday", p["s1"]), ("weekend", p["s2"]))])
time_axis(fig)
fig.update_yaxes(title="ความหนาแน่น", range=[0, max(prof.max()) * 1.2])
fig.update_layout(hovermode="x unified")
st.plotly_chart(style_fig(fig, 360, margin=dict(l=10, r=80, t=20, b=10)))

# ── แผนที่ + 10 จุด ──────────────────────────────────────
st.subheader("จุดที่หนาแน่นที่สุดในแต่ละช่วงเวลา")
c1, c2 = st.columns([3, 1])
band = c1.segmented_control("ช่วงเวลา", list(BANDS), default="pm_peak", key="band",
                            format_func=lambda b: f"{BANDS[b][0]} {BANDS[b][1]}") or "pm_peak"
dt = c2.segmented_control("ประเภทวัน", list(DAY_TH), default="weekday", key="daytype", format_func=DAY_TH.get) or "weekday"

agg = (fact[(fact["time_band"] == band) & (fact["day_type"] == dt)]
       .groupby("cam_region")["density"].median().rename("density").reset_index())
m = cams.merge(agg, on="cam_region").dropna(subset=["density"])
m["color"] = m["density"].apply(ramp_rgb)
m["d_txt"] = m["density"].map("{:.2f}".format)
top = m.nlargest(10, "density").sort_values("density")

left, right = st.columns([3, 2])
with left:
    layer = dots(m[["cam_region", "lon", "lat", "color", "d_txt", "road_name", "region_th"]], "cams")
    st.pydeck_chart(deck([layer], "<b>{road_name}</b><br/>กล้อง {cam_region} · {region_th}<br/>ความหนาแน่น <b>{d_txt}</b>",
                         view(zoom=10.3)),
                    height=470, key="map_overview", on_select=map_picker("map_overview", "cams", "cam_region", "cam_overview"),
                    selection_mode="single-object")
    st.caption("สีเข้ม = หนาแน่นมาก · คลิกจุดเพื่อดูรายละเอียดกล้องด้านล่าง")
with right:
    f2 = go.Figure(go.Bar(x=top["density"], y=top["label"], orientation="h", marker_color=p["s1"],
                          text=top["d_txt"], textposition="outside", cliponaxis=False,
                          hovertemplate="%{y}<br>ความหนาแน่น %{x:.2f}<extra></extra>"))
    f2.update_xaxes(range=[0, 1.12], title="ความหนาแน่นค่ากลาง", showgrid=False)
    f2.update_yaxes(title=None)
    st.markdown(f"**10 จุดที่หนาแน่นที่สุด · {DAY_TH[dt]} ช่วง{BANDS[band][0]}**")
    st.plotly_chart(style_fig(f2, 430, margin=dict(l=10, r=30, t=10, b=10)))

# ── รายกล้อง ─────────────────────────────────────────────
opts = cams.sort_values("label")["cam_region"].tolist()
if st.session_state.get("cam_overview") not in opts:
    st.session_state["cam_overview"] = top["cam_region"].iloc[-1]
lab = cams.set_index("cam_region")["label"]
with st.expander("รายละเอียดรายกล้อง", expanded=True):
    cr = st.selectbox("กล้อง", opts, key="cam_overview", format_func=lambda c: lab.get(c, c))
    one = fact[fact["cam_region"] == cr]
    pr = one.groupby(["day_type", "tod"])["density"].median().unstack(0).rolling(3, center=True, min_periods=1).mean()
    f3 = go.Figure()
    xx = tod_dt(pr.index)
    for d, color in (("weekday", p["s1"]), ("weekend", p["s2"])):
        if d in pr:
            f3.add_trace(go.Scatter(x=xx, y=pr[d], mode="lines", line=dict(color=color, width=2.2), name=DAY_TH[d],
                                    hovertemplate="%{x|%H:%M} น. %{y:.2f}<extra>" + DAY_TH[d] + "</extra>"))
    end_labels(f3, xx.iloc[-1], [(pr[d].iloc[-1], DAY_TH[d], c) for d, c in (("weekday", p["s1"]), ("weekend", p["s2"])) if d in pr])
    time_axis(f3)
    f3.update_yaxes(title="ความหนาแน่น", range=[0, 1.05])
    st.plotly_chart(style_fig(f3, 300, margin=dict(l=10, r=80, t=10, b=10)))
    info = cams.set_index("cam_region").loc[cr]
    st.caption(f"{info['road_name']} · {info['region_th']} · รูปแบบการจราจร: {info['cluster_th']}")

with st.expander("ข้อมูลและวิธีคำนวณ"):
    st.markdown(
        "- ความหนาแน่น = PCU ในพื้นที่นับ (ROI) ÷ ค่า P95 ของกล้องเดียวกัน (รถ 2 ล้อ = 0.5 PCU · 4 ล้อขึ้นไป = 1 PCU) "
        "จึงบอกว่ากล้องนั้นแน่นแค่ไหนเมื่อเทียบกับระดับปกติของตัวเอง\n"
        "- ช่วงเวลา: เช้า 06:30–09:00 · กลางวัน 09:00–15:30 · เย็น 15:30–19:30 · ค่ำ 19:30–21:00\n"
        "- วันหยุดมี 2 วัน (29–30 ส.ค.) และมีฝนตกทั้ง 2 วัน"
    )
    out = m[["cam_region", "road_name", "road_name_en", "region_th", "density"]].sort_values("density", ascending=False)
    st.dataframe(out, hide_index=True)
    download(out, f"density_{band}_{dt}.csv")
