"""Bangkok Pulse dashboard · รันจาก C:/GoGo-Data:  python -m streamlit run app/streamlit_app.py"""
import streamlit as st

from data import PERIOD, SOURCES

st.set_page_config(page_title="Bangkok Pulse · การจราจรกรุงเทพฯ จากภาพ CCTV", layout="wide")

nav = st.navigation({
    "ภาพรวม": [
        st.Page("pages/0_summary.py", title="สรุปผลการวิเคราะห์", default=True),
        st.Page("pages/1_overview.py", title="ความหนาแน่นตามเวลาและพื้นที่"),
    ],
    "ผลการวิเคราะห์": [
        st.Page("pages/2_direction.py", title="A1 ความไม่สมดุลระหว่างทิศ"),
        st.Page("pages/3_rain.py", title="A2 ผลของฝน"),
        st.Page("pages/4_clusters.py", title="A3 รูปแบบการจราจรรายจุด"),
        st.Page("pages/5_area_factors.py", title="A4–A5 โรงเรียนและเรื่องร้องเรียน"),
    ],
    "ข้อมูล": [
        st.Page("pages/6_data_quality.py", title="คุณภาพข้อมูลและแบบจำลอง"),
    ],
})

with st.sidebar:
    st.markdown("**Bangkok Pulse**  \nวิเคราะห์การจราจรกรุงเทพฯ จากภาพ CCTV")
    st.caption(f"กล้อง 99 จุด · ทุก 10 นาที 06:00–21:00 · {PERIOD}")
    st.caption("ความหนาแน่น (density) = ปริมาณรถใน ROI ÷ ค่า P95 ของกล้องนั้น · 1 = ระดับแน่นปกติสูงสุดของกล้อง (เกิน 1 ได้)")
    st.caption("เปลี่ยนธีมสว่าง / มืด: เมนู ⋮ มุมขวาบน → Settings")

nav.run()

st.divider()
st.caption(f"แหล่งข้อมูล: {SOURCES} · ช่วงข้อมูล {PERIOD} · 2110403 DSDE-CEDT")
