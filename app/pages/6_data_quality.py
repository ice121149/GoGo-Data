import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

from data import (IMG_DIR, REGION_TH, cam_label, download, header, kpi, load_detections, load_fact, load_processed, load_roi, pal,
                  read_csv, style_fig)

p = pal()
cov = read_csv("01_parse_qc/coverage_by_camera.csv")
met = read_csv("09_validation/metrics.csv")
sweep = read_csv("09_validation/conf_sweep.csv")
test = met[(met["variant"] == "all") & (met["split"] == "test")].set_index("stratum")
allt = test.loc["all"]
STR_TH = {"day": "กลางวัน", "night": "กลางคืน", "rain": "ฝนตก", "dense": "รถหนาแน่น", "all": "รวม"}

header(
    f"YOLO ตรวจพบรถราว {allt['k'] * 10:.0f} ใน 10 คัน และนับผิดน้อย (precision {allt['precision']:.2f}) — จึงวิเคราะห์ความหนาแน่นเทียบภายในกล้องเดียวกัน",
    "เทียบผลตรวจจับของ YOLO (yolo11m, conf 0.25) กับการนับด้วยคน 100 ภาพ 66 กล้อง สุ่มแบบแบ่งชั้น (กลางวัน กลางคืน ฝน หนาแน่น) "
    "แยกชุดปรับค่าและชุดทดสอบ",
)

k1, k2, k3, k4 = st.columns(4)
kpi(k1, "ภาพที่ใช้ได้", f"{int(cov['n_ok'].sum()):,}", f"จาก {int(cov['n_files'].sum()):,} ภาพ ({cov['n_ok'].sum() / cov['n_files'].sum():.0%})")
kpi(k2, "อัตราตรวจพบ k (ชุดทดสอบ)", f"{allt['k']:.2f}", f"95% CI [{allt['k_lo']:.2f}, {allt['k_hi']:.2f}]")
kpi(k3, "Precision", f"{allt['precision']:.2f}", "กรอบที่ตรวจพบเป็นรถจริง")
kpi(k4, "MAE", f"{allt['MAE']:.1f} คัน/ภาพ", "ชุดทดสอบ 40 ภาพ")

# ── k ตามสภาพ ────────────────────────────────────────────
st.subheader("อัตราตรวจพบตามสภาพภาพ (ชุดทดสอบ)")
d = test.loc[["day", "rain", "dense", "night"]].reset_index()
d["name"] = d["stratum"].map(STR_TH)
fig = go.Figure(go.Bar(
    x=d["name"], y=d["k"], marker_color=[p["muted"] if s == "night" else p["s1"] for s in d["stratum"]],
    error_y=dict(type="data", symmetric=False, array=d["k_hi"] - d["k"], arrayminus=d["k"] - d["k_lo"], color=p["ink2"]),
    text=d["k"].map("{:.2f}".format), textposition="inside", insidetextanchor="start",
    customdata=d[["n_img", "recall", "precision"]],
    hovertemplate="%{x}<br>k %{y:.2f}<br>recall %{customdata[1]:.2f} · precision %{customdata[2]:.2f}<br>%{customdata[0]} ภาพ<extra></extra>"))
fig.add_hline(y=1, line_dash="dot", line_color=p["ink2"], annotation_text="ตรวจพบครบ", annotation_position="top left")
fig.update_yaxes(title="k = จำนวนที่ YOLO พบ ÷ จำนวนที่คนนับ", range=[0, 1.25])
fig.update_xaxes(title=None)
st.plotly_chart(style_fig(fig, 340))
st.caption("กลางคืนตรวจพบต่ำสุด (สีเทา) · เพราะ YOLO นับขาดใกล้เคียงกันในกล้องเดียวกัน การเทียบความหนาแน่นกับค่า P95 ของกล้องตัวเองจึงลดผลของการนับขาด")

# ── ภาพตัวอย่าง ───────────────────────────────────────────
st.subheader("ตัวอย่างผลตรวจจับและพื้นที่นับ")
if not IMG_DIR.exists():
    st.info(f"ไม่พบโฟลเดอร์ภาพ `{IMG_DIR}` · ส่วนนี้ต้องรันบนเครื่องที่มีภาพ CCTV")
else:
    proc = load_processed()
    roi = load_roi()
    c1, c2, c3 = st.columns([1, 1, 2])
    cam_ids = sorted(proc["camera_id"].unique(), key=lambda x: x.zfill(8))
    fc = load_fact().drop_duplicates("camera_id").set_index("camera_id")
    road_th = fc["road_name"].fillna(fc["road_name_en"]).fillna("ไม่ทราบถนน")
    cam = c1.selectbox("กล้อง", cam_ids, index=cam_ids.index("233") if "233" in cam_ids else 0,
                       format_func=lambda c: cam_label(road_th.get(c, "ไม่ทราบถนน"), "road", c))
    pc = proc[proc["camera_id"] == cam]
    day = c2.selectbox("วันที่", sorted(pc["date"].unique()))
    pdd = pc[pc["date"] == day].sort_values("tod")
    tods = pdd["tod"].tolist()
    t = c3.select_slider("เวลา", options=tods, value=min(tods, key=lambda x: abs(int(x[:2]) - 8)))
    row = pdd[pdd["tod"] == t].iloc[0]

    det = load_detections(cam)
    det = det[(det["path"] == row["path"]) & (det["conf"] >= 0.25) & det["vehicle_group"].isin(["two_wheel", "four_plus"])]
    regions = roi.get(cam, {}).get("regions", [])

    def inside(x, y, poly):
        n, ok = len(poly), False
        for i in range(n):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                ok = not ok
        return ok

    S = 2
    img = Image.open(IMG_DIR / row["path"]).convert("RGB")
    img = img.resize((img.width * S, img.height * S))
    dr = ImageDraw.Draw(img, "RGBA")
    for reg in regions:
        dr.polygon([(x * S, y * S) for x, y in reg["points"]], outline=(242, 166, 0, 255), fill=(242, 166, 0, 45), width=2)
    n_in = {"two_wheel": 0, "four_plus": 0}
    for _, b in det.iterrows():
        inn = any(inside(b["bx"], b["by"], reg["points"]) for reg in regions)
        col = ((51, 140, 237) if b["vehicle_group"] == "four_plus" else (231, 102, 36)) if inn else (170, 170, 170)
        dr.rectangle([b["x1"] * S, b["y1"] * S, b["x2"] * S, b["y2"] * S], outline=col + (255,), width=2)
        if inn:
            n_in[b["vehicle_group"]] += 1

    a, b_ = st.columns([3, 2])
    a.image(img, caption=f"กล้อง {cam} · {day} {t} น. · สภาพแสง: {row['light']}")
    with b_:
        st.markdown("กรอบสีเหลือง = พื้นที่นับ (ROI) · สีน้ำเงิน = รถ 4 ล้อขึ้นไป · สีส้ม = รถ 2 ล้อ · สีเทา = นอกพื้นที่นับ")
        kpi(st, "รถในพื้นที่นับ", f"{n_in['four_plus']} + {n_in['two_wheel']}", "4 ล้อขึ้นไป + 2 ล้อ (ยังไม่ตัดรถจอดนิ่ง)")
        fr = load_fact()
        fr = fr[(fr["camera_id"] == cam) & (fr["date"] == day) & (fr["tod"] == t)]
        if not fr.empty:
            fr = fr.assign(region=fr["region"].map(REGION_TH).fillna(fr["region"]))
            st.dataframe(fr[["region", "pcu", "density"]], hide_index=True, column_config={
                "region": "พื้นที่นับ", "pcu": st.column_config.NumberColumn("PCU", format="%.1f"),
                "density": st.column_config.NumberColumn("ความหนาแน่น", format="%.2f")})

with st.expander("ความครอบคลุมของภาพรายกล้อง"):
    c = cov.sort_values("coverage_pct")
    fc = px.bar(c, x="camera_id", y="coverage_pct", hover_data=["n_files", "n_ok", "n_frozen", "n_glitch", "n_placeholder"])
    fc.update_traces(marker_color=p["s1"])
    fc.update_layout(xaxis_type="category")
    fc.update_xaxes(title="กล้อง", showticklabels=False)
    fc.update_yaxes(title="ภาพที่ใช้ได้ (%)", range=[0, 100])
    st.plotly_chart(style_fig(fc, 280))
    bad = {"n_frozen": "ภาพค้าง", "n_glitch": "ภาพผิดเพี้ยน", "n_placeholder": "ภาพแทนที่ (กล้องดับ)", "n_dark": "ภาพมืด",
           "n_blank": "ภาพว่าง", "n_corrupt": "ไฟล์เสีย", "n_bad_name": "ชื่อไฟล์ผิด", "n_dup_slot": "ภาพซ้ำช่วงเวลา"}
    st.dataframe(c[list(bad)].sum().rename(index=bad).rename("จำนวนภาพที่คัดออก").reset_index().rename(columns={"index": "สาเหตุ"}),
                 hide_index=True)
    download(cov, "coverage_by_camera.csv")

with st.expander("ข้อมูลและวิธีคำนวณ"):
    st.markdown(
        "- k = ผลรวมที่ YOLO ตรวจพบ ÷ ผลรวมที่คนนับ · MAE = ค่าเฉลี่ยความคลาดเคลื่อนสัมบูรณ์ต่อภาพ · CI จาก bootstrap 2,000 รอบรายกล้อง\n"
        "- เลือก conf 0.25 จากชุดปรับค่า (tune) แล้ววัดผลบนชุดทดสอบ (test) ที่ไม่ได้ใช้ปรับค่า"
    )
    sw = sweep[sweep["split"] == "tune"].assign(stratum=lambda x: x["stratum"].map(STR_TH).fillna(x["stratum"]))
    fs = px.line(sw, x="conf", y="MAE", color="stratum", markers=True)
    fs.add_vline(x=0.25, line_dash="dot", line_color=p["ink2"], annotation_text="ใช้ 0.25")
    fs.update_xaxes(title="conf threshold")
    fs.update_yaxes(title="MAE (คัน/ภาพ)")
    st.plotly_chart(style_fig(fs, 280, show_legend=True, legend=dict(title=None)))
    st.dataframe(met, hide_index=True)
    download(met, "yolo_metrics.csv")
