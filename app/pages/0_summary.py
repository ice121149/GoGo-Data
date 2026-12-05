import streamlit as st

from data import CLUSTER_ORDER, CLUSTER_TH, PERIOD, action_key, header, kpi, load_clusters, load_fact, peak_of, read_csv

fact = load_fact()
wd_t, wd_v = peak_of("weekday")
we_t, we_v = peak_of("weekend")
win = read_csv("10_a1/a1_windows.csv")
lv = win["action_level"].map(action_key)
tests = read_csv("11_a2/a2_tests.csv")
w_raw = tests[(tests["test"] == "wilcoxon_delta") & (tests["variant"] == "raw")].iloc[0]
dcam = read_csv("11_a2/a2_delta_by_camera.csv")
top10 = dcam[dcam["rankable"].astype(str).eq("True")].nlargest(10, "delta_raw")["delta_raw"]
sizes = load_clusters()["area_cluster"].value_counts()
a4 = read_csv("13_a4_a5/a4_spearman.csv")
a5 = read_csv("13_a4_a5/a5_spearman.csv")
rel = list(a4[a4["subset"] == "dry_only"]["p"]) + list(a5["p"])
met = read_csv("09_validation/metrics.csv")
k_test = met[(met["variant"] == "all") & (met["split"] == "test") & (met["stratum"] == "all")].iloc[0]
proc_ok = int(read_csv("01_parse_qc/coverage_by_camera.csv")["n_ok"].sum())

header(
    "สรุปผลการวิเคราะห์การจราจรกรุงเทพฯ จากภาพ CCTV",
    f"ภาพนิ่งจากกล้อง CCTV ของกรุงเทพมหานคร 99 จุด ทุก 10 นาที ระหว่าง 06:00–21:00 น. · {PERIOD} · "
    f"ตรวจจับรถด้วย YOLO แล้วคำนวณความหนาแน่นในพื้นที่ถนนที่กำหนด (ROI) ของแต่ละกล้อง",
)

k1, k2, k3, k4 = st.columns(4)
kpi(k1, "จุดกล้อง", f"{fact['camera_id'].nunique()}", f"{fact['cam_region'].nunique()} ทิศ/พื้นที่นับ")
kpi(k2, "ภาพที่ผ่านการคัดกรอง", f"{proc_ok:,}", "98% ของภาพทั้งหมด")
kpi(k3, "ช่วงข้อมูล 10 นาที", f"{len(fact):,}", "ต่อกล้องและทิศ")
kpi(k4, "แหล่งข้อมูลเสริม", "4", "BMA Rain · Open-Meteo · OSM · Traffy")

st.subheader("ข้อค้นพบหลัก")

rows = [
    ("pages/1_overview.py", "ความหนาแน่นตามเวลา",
     "การจราจรหนาแน่นที่สุดเมื่อใด",
     f"วันธรรมดาหนาแน่นสูงสุดราว {wd_t} น. วันหยุดสูงสุดราว {we_t} น. และวันหยุดช่วงเช้าเบาบางกว่าวันธรรมดาชัดเจน",
     f"{wd_v:.2f}", "สูงสุดวันธรรมดา"),
    ("pages/2_direction.py", "A1 ความไม่สมดุลระหว่างทิศ",
     "ถนนใดควรจัดการช่องจราจรตามทิศ",
     "ไม่มีถนนคู่ใดผ่านเกณฑ์ผันช่องจราจร ถนนเจริญนคร (P6) และพระราม 5 (P8) ขาออกช่วงบ่ายผ่านเกณฑ์ระดับกลาง "
     "ควรปรับรอบสัญญาณไฟหรือวางเจ้าหน้าที่",
     f"{(lv == 'high').sum()} / 9", "คู่ที่ควรผันช่องจราจร"),
    ("pages/3_rain.py", "A2 ผลของฝน",
     "ฝนทำให้การจราจรหนาแน่นขึ้นหรือไม่",
     f"ในภาพรวมไม่ (ส่วนต่างเฉลี่ย {w_raw['mean']:+.3f}, p = {w_raw['p']:.2f}) "
     f"แต่มี 10 จุดที่หนาแน่นขึ้น {top10.min():+.2f} ถึง {top10.max():+.2f} เมื่อฝนตก",
     "10", "จุดที่อ่อนไหวต่อฝน"),
    ("pages/4_clusters.py", "A3 รูปแบบการจราจรรายจุด",
     "แต่ละจุดมีรูปแบบการจราจรต่างกันอย่างไร",
     " · ".join(f"{CLUSTER_TH[c]} {sizes.get(c, 0)} จุด" for c in CLUSTER_ORDER)
     + " · สถานที่รอบกล้องไม่ได้อธิบายความต่างระหว่างกลุ่ม",
     "4", "รูปแบบการจราจร"),
    ("pages/5_area_factors.py", "A4–A5 โรงเรียนและเรื่องร้องเรียน",
     "โรงเรียนและเรื่องร้องเรียน Traffy สัมพันธ์กับความหนาแน่นหรือไม่",
     "ไม่พบความสัมพันธ์ที่มีนัยสำคัญทางสถิติในทุกความสัมพันธ์ที่ทดสอบ",
     f"{sum(p < 0.05 for p in rel)} / {len(rel)}", "ความสัมพันธ์ที่พบ"),
    ("pages/6_data_quality.py", "คุณภาพข้อมูลและแบบจำลอง",
     "ข้อมูลเชื่อถือได้เพียงใด",
     f"YOLO ตรวจพบรถราว {k_test['k']:.0%} ของจำนวนที่คนนับ (precision {k_test['precision']:.2f}) "
     "จึงใช้ความหนาแน่นเทียบภายในกล้องเดียวกัน ไม่เทียบจำนวนรถข้ามกล้อง",
     f"{k_test['k']:.2f}", "อัตราตรวจพบของ YOLO"),
]

for page, name, q, a, num, num_lbl in rows:
    with st.container(border=True):
        c1, c2, c3 = st.columns([5, 1.4, 1.3], vertical_alignment="center")
        with c1:
            st.caption(name)
            st.markdown(f"**{q}**  \n{a}")
        kpi(c2, num_lbl, num)
        c3.page_link(page, label="ดูรายละเอียด")

with st.expander("ขั้นตอนการทำงาน (workflow)"):
    st.markdown(
        """
| ขั้น | งาน | ผลลัพธ์ |
|---|---|---|
| 1 | ตรวจคุณภาพภาพ: ชื่อไฟล์ ภาพเสีย ภาพค้าง ภาพมืด ภาพซ้ำ | 60,197 ภาพที่ใช้ได้ |
| 2 | ตรวจจับรถด้วย YOLO (yolo11m) และปรับภาพก่อนตรวจจับ | กรอบรถ 865,386 กรอบ |
| 3 | กำหนดพื้นที่นับ (ROI) รายกล้อง ตัดรถจอดนิ่ง แปลงเป็น PCU | ความหนาแน่นราย 10 นาที |
| 4 | รวมกับข้อมูลฝน (BMA Rain, Open-Meteo) ถนนและสถานที่ (OSM) และ Traffy Fondue | ตาราง fact_traffic 71,190 แถว |
| 5 | ตรวจความแม่นของ YOLO กับการนับด้วยคน 100 ภาพ | k, MAE, precision, recall |
| 6 | วิเคราะห์ A1–A5 และนำเสนอใน dashboard นี้ | ข้อค้นพบด้านบน |
"""
    )
