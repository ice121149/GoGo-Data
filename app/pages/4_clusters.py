import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data import (CLUSTER_ORDER, CLUSTER_TH, PERIOD, cluster_color, deck, dots, download, header, hex_rgb,
                  load_clusters, pal, read_csv, style_fig, view)

p = pal()
cl = load_clusters()
prof = read_csv("12_a3/a3_cluster_profile.csv").set_index("area_cluster")
poi = read_csv("12_a3/a3_poi_by_cluster.csv")
kw = read_csv("12_a3/a3_kruskal.csv")
ksel = read_csv("12_a3/a3_k_selection.csv")
H = list(range(6, 21))
sizes = cl["area_cluster"].value_counts()
peak = {c: H[int(prof.loc[c, [str(h) for h in H]].astype(float).values.argmax())] for c in CLUSTER_ORDER}

header(
    "จุดกล้องแบ่งได้ 4 รูปแบบตามช่วงเวลาที่หนาแน่น — สถานที่รอบกล้องไม่ได้อธิบายความแตกต่าง",
    f"จัดกลุ่ม 99 กล้องด้วย k-means จากรูปทรงความหนาแน่นรายชั่วโมงวันธรรมดา (ปรับค่าสูงสุดของแต่ละกล้องเป็น 1) · {PERIOD}",
)

# ── small multiples ──────────────────────────────────────
fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.03,
                    subplot_titles=[f"<b>{CLUSTER_TH[c]}</b><br>{sizes.get(c, 0)} จุด · สูงสุด {peak[c]}:00 น." for c in CLUSTER_ORDER])
for i, c in enumerate(CLUSTER_ORDER, start=1):
    for _, r in cl[cl["area_cluster"] == c].iterrows():
        fig.add_trace(go.Scatter(x=H, y=[r[f"h{h}"] for h in H], mode="lines", line=dict(color=p["muted_line"], width=1),
                                 hovertemplate=f"{r['road']} ({r['camera_id']})<br>%{{x}}:00 น. %{{y:.2f}}<extra></extra>"),
                      row=1, col=i)
    fig.add_trace(go.Scatter(x=H, y=[prof.loc[c, str(h)] for h in H], mode="lines", line=dict(color=cluster_color(c), width=3.5),
                             hovertemplate="ค่าเฉลี่ยกลุ่ม %{x}:00 น. %{y:.2f}<extra></extra>"), row=1, col=i)
fig.update_xaxes(tickvals=[6, 9, 12, 15, 18], ticktext=["06", "09", "12", "15", "18"], title=None)
fig.update_yaxes(title_text="ความหนาแน่น (เทียบค่าสูงสุดของกล้อง)", row=1, col=1, range=[0, 1.05])
fig.update_annotations(font_size=13)
st.plotly_chart(style_fig(fig, 340, margin=dict(l=10, r=10, t=60, b=10)))
st.caption("เส้นสี = ค่าเฉลี่ยของกลุ่ม · เส้นสีเทา = แต่ละกล้องในกลุ่ม · แกนนอน = ชั่วโมง")

# ── แผนที่ ───────────────────────────────────────────────
st.subheader("ตำแหน่งของแต่ละรูปแบบ")
sel = st.segmented_control("เลือกรูปแบบ", CLUSTER_ORDER, default="midday-plateau", key="cluster_sel",
                           format_func=lambda c: f"{CLUSTER_TH[c]} ({sizes.get(c, 0)})") or "midday-plateau"
m = cl[["camera_id", "road", "lat", "lon", "area_cluster", "cluster_th", "peak_hour", "mean_density"]].copy()
on = m["area_cluster"] == sel
m["color"] = [hex_rgb(cluster_color(sel)) if s else p["map_muted"] for s in on]
m["r"] = [330 if s else 170 for s in on]
m["d_txt"] = m["mean_density"].map("{:.2f}".format)
m = pd.concat([m[~on], m[on]])
left, right = st.columns([1, 1])
with left:
    st.pydeck_chart(deck([dots(m, "cl", radius_col="r")],
                         "<b>{road}</b> · กล้อง {camera_id}<br/>รูปแบบ: {cluster_th}<br/>สูงสุด {peak_hour}:00 น.",
                         view(zoom=10.3)), height=430)
with right:
    lst = cl[cl["area_cluster"] == sel][["camera_id", "road", "peak_hour", "mean_density"]].sort_values("peak_hour")
    st.markdown(f"**กล้องในกลุ่ม “{CLUSTER_TH[sel]}”**")
    st.dataframe(lst, hide_index=True, height=390, column_config={
        "camera_id": "กล้อง", "road": "ถนน", "peak_hour": st.column_config.NumberColumn("ชั่วโมงสูงสุด", format="%d:00"),
        "mean_density": st.column_config.NumberColumn("ความหนาแน่นเฉลี่ย", format="%.2f")})

with st.expander("ข้อมูลและวิธีคำนวณ"):
    st.markdown(
        "- ใช้ k-means ทดลอง k = 3–6 · k = 4 ให้ค่า silhouette สูงสุด (0.21 ซึ่งถือว่าโครงสร้างกลุ่มไม่ชัดมาก) "
        "และกลุ่มเล็กสุดยังมี 12 กล้อง\n"
        "- ทดสอบว่าจำนวนสถานที่รอบกล้อง 500 ม. (OpenStreetMap) ต่างกันระหว่างกลุ่มหรือไม่ด้วย Kruskal–Wallis: "
        "ไม่มีตัวแปรใดต่างอย่างมีนัยสำคัญ (p > 0.08 ทุกตัว)"
    )
    c1, c2, c3 = st.columns([3, 2, 2])
    with c1:
        q = poi.copy()
        q["area_cluster"] = q["area_cluster"].map(CLUSTER_TH)
        st.markdown("**สถานที่เฉลี่ยรอบกล้อง (500 ม.)**")
        st.dataframe(q, hide_index=True)
    with c2:
        st.markdown("**Kruskal–Wallis**")
        st.dataframe(kw, hide_index=True, column_config={"p": st.column_config.NumberColumn(format="%.3f")})
    with c3:
        fk = px.line(ksel, x="k", y="silhouette", markers=True)
        fk.update_traces(line_color=p["s1"])
        fk.add_vline(x=4, line_dash="dot", line_color=p["ink2"])
        st.markdown("**การเลือกจำนวนกลุ่ม**")
        st.plotly_chart(style_fig(fk, 230))
    download(cl, "a3_clusters.csv")
