# Bangkok Pulse — Bangkok CCTV Image Analysis

2110403 Data Science and Data Engineering (DSDE-CEDT) · Project 2026/1

เปลี่ยนภาพ CCTV กทม. 100 กล้อง (~61,000 ภาพ, 24–31 ส.ค. 2026) เป็นตาราง density การจราจรราย 10 นาที
รวมกับข้อมูลฝน, OpenStreetMap และ Traffy Fondue แล้ววิเคราะห์รูปแบบเชิงพื้นที่/เวลา และแสดงผลบน dashboard

## Components

| Component | ทำอะไร | อยู่ที่ |
|---|---|---|
| Web scraping (required task) | BMA-Rain (Playwright, เว็บฝน กทม.) · Open-Meteo (API) · OpenStreetMap (Overpass API) · Traffy Fondue | `web-scrape/` |
| 1. Data Engineering | parse + QC ภาพ → ตรวจกล้อง → preprocess → YOLO detect → ROI → density → fact table · workflow ด้วย Prefect | `step1/01–07`, `flows/pipeline.py` |
| (คุณภาพข้อมูล) | สุ่ม 100 ภาพให้ทีมนับมือ แล้วประเมินความแม่นของ YOLO | `step1/08–09` |
| 2. Data Science | A1 ทิศไม่สมดุล (ผันช่อง) · A2 ผลของฝน · A3 จัดกลุ่มกล้อง (k-means) · A4 วันธรรมดา vs วันหยุด · A5 เทียบกับ Traffy | `step1/10–13` |
| 3. BI Dashboard | Streamlit 7 หน้า (สรุปผล, ความหนาแน่น, A1–A5, คุณภาพข้อมูล) | `app/` |
| 4. Insights | ข้อสรุปของแต่ละการวิเคราะห์ | `step1/output/*/summary.txt` และหน้าสรุปผลใน dashboard |

## โครงสร้างโฟลเดอร์

```
app/               Streamlit dashboard (streamlit_app.py + pages/)
flows/pipeline.py  Prefect flow รันทั้ง pipeline ในคำสั่งเดียว
step1/             สคริปต์ 01–13 + output/ (ผลลัพธ์ทุกขั้น รวม parquet/CSV/กราฟ)
web-scrape/        scraper 4 แหล่ง + ข้อมูลที่ดึงมาแล้ว
cctv_info.csv      ข้อมูลกล้อง 100 ตัว
```

## ติดตั้ง

```bash
pip install -r step1/requirements.txt
pip install -r app/requirements.txt
python -m playwright install chromium   # ใช้เฉพาะตอน scrape BMA-Rain ใหม่
```

## รัน

ทุกคำสั่งรันจากโฟลเดอร์นี้ (root ของโปรเจกต์)

**Dashboard** — ใช้ผลใน `step1/output/` ที่ให้มาแล้ว ไม่ต้องรัน pipeline ก่อน

```bash
python -m streamlit run app/streamlit_app.py     # → http://localhost:8501
```

**Pipeline** — ขั้นที่มีผลอยู่แล้วจะถูกข้าม

```bash
python flows/pipeline.py                 # รันขั้นที่ยังไม่มีผล
python flows/pipeline.py --from 07       # รันใหม่ตั้งแต่ขั้น 07
python flows/pipeline.py --force         # รันใหม่ทั้งหมด (scrape + YOLO ใช้เวลานาน)
```

## ข้อมูลที่ไม่ได้อยู่ในโฟลเดอร์นี้

* **ภาพ CCTV ดิบ** (1.7 GB) — ดาวน์โหลดจาก Google Drive ของรายวิชา
  https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni
  แล้ววางไว้ที่ `cctv_images/` (ต้องใช้เมื่อรันขั้น 01–04 ใหม่ และแท็บภาพตัวอย่างในหน้าคุณภาพข้อมูล)
* **โมเดล YOLO** (`*.pt`) — ultralytics ดาวน์โหลดให้อัตโนมัติตอนรันขั้น 04

## เอกสารเพิ่มเติม

* `step1/README.md` — รายละเอียดวิธีการและผลของทุกขั้น 01–13
* `web-scrape/*/README.md` — วิธีดึงข้อมูลแต่ละแหล่ง
