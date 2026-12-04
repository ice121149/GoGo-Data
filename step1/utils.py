"""ฟังก์ชันที่ใช้ร่วมกันใน step1"""
import re
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # โฟลเดอร์ Project
IMG_DIR = ROOT / "cctv_images"
OUT_DIR = ROOT / "step1" / "output"
# ผลลัพธ์ของแต่ละ script แยกโฟลเดอร์ตามชื่อ script
OUT_01 = OUT_DIR / "01_parse_qc"       # images.parquet, images_raw.parquet, coverage_by_camera.csv, qc_examples.jpg
OUT_02 = OUT_DIR / "02_camera_audit"   # audit_sheets/, camera_audit.csv
OUT_03 = OUT_DIR / "03_preprocess"     # preprocess_examples.jpg
OUT_04 = OUT_DIR / "04_detect"         # detections.parquet, processed.parquet, preview/
OUT_05 = OUT_DIR / "05_roi"            # roi.json, preview/
SLOTS_PER_DAY = 90                              # 06:00–20:50 ทุก 10 นาที

# เวลาพระอาทิตย์ขึ้น/ตกโดยประมาณของ กทม. ปลาย ส.ค. (ภายหลังแทนด้วยค่าจาก Open-Meteo)
SUNRISE_MIN = 6 * 60 + 5
SUNSET_MIN = 18 * 60 + 35


def parse_filename(name: str):
    """'{id}_{ชื่อจุด}_{คำอธิบายมุม}_{YYYYMMDD}_{HHMMSS}.jpg' -> dict หรือ None ถ้าไม่ตรงรูปแบบ"""
    parts = name.rsplit(".", 1)[0].split("_")
    if len(parts) < 4 or not re.fullmatch(r"\d{8}", parts[-2]) or not re.fullmatch(r"\d{6}", parts[-1]):
        return None
    middle = parts[1:-2]
    return {
        "camera_id": parts[0],
        "location": middle[0] if middle else "",
        "view_desc": "_".join(middle[1:]),          # เช่น "รถมาจากแยกลาดพร้าว-มุ่งหน้า"
        "ts": datetime.strptime(parts[-2] + parts[-1], "%Y%m%d%H%M%S"),
    }


def to_slot(ts, minutes: int = 10):
    """ปัดเวลาลงเป็นช่อง 10 นาที เช่น 06:21:00 -> 06:20, 08:15:00 -> 08:10
    (ใช้ปัดลง ไม่ใช่ปัดใกล้สุด เพราะบางกล้องถ่ายที่ :05/:15/:25 ถ้าปัดใกล้สุดจะชนช่องเดียวกัน)"""
    step = minutes * 60
    midnight = ts.replace(hour=0, minute=0, second=0, microsecond=0)
    secs = (ts - midnight).total_seconds()
    return midnight + timedelta(seconds=(secs // step) * step)


def light_period(ts) -> str:
    """day / twilight (±30 นาทีจากพระอาทิตย์ขึ้น-ตก) / night"""
    t = ts.hour * 60 + ts.minute
    if SUNRISE_MIN + 30 <= t <= SUNSET_MIN - 30:
        return "day"
    if SUNRISE_MIN - 30 <= t < SUNRISE_MIN + 30 or SUNSET_MIN - 30 < t <= SUNSET_MIN + 30:
        return "twilight"
    return "night"
