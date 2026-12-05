# ส่งต่องาน Bangkok Pulse — สถานะ ณ ส. 5 ธ.ค. 2026 (หลังวิเคราะห์ A1–A5)

> อ่านไฟล์นี้ก่อนเริ่มทำต่อ · รายละเอียดแต่ละ script และคอลัมน์ทุกไฟล์อยู่ใน [`step1/README.md`](step1/README.md) · แผนภาพรวมอยู่ใน [`GoGo Data v2.md`](GoGo%20Data%20v2.md)
> **ส่งงาน อา. 6 ธ.ค. 2026**

---

## 1. ทำอะไรเสร็จแล้ว

ทำตามหัวข้อ 1.1 ใน `GoGo Data v2.md` ครบขั้น 1–8 แล้ว (ส่วนภาพ CCTV → กรอบรถ)

| ขั้น | script | ผลลัพธ์หลัก | สถานะ |
| --- | --- | --- | --- |
| 1–6 Parse + ตรวจคุณภาพภาพ | `step1/01_parse_qc.py` | `step1/output/01_parse_qc/images.parquet` | ✅ ใช้ได้ 60,197 / 61,319 ภาพ (98%) |
| Camera audit | `step1/02_camera_audit.py` | `step1/output/02_camera_audit/camera_audit.csv` | ✅ กรอกครบ 100 กล้อง ตรวจแล้ว (`review = ok`) |
| Preprocess | `step1/03_preprocess.py` (+ สำเนา `preprocess.py`) | ฟังก์ชัน `preprocess()` | ✅ ใช้ใน YOLO แล้ว |
| 7 YOLO | `step1/04_detect.py` | `step1/output/04_detect/detections.parquet` | ✅ ครบทุกภาพ 865,386 กรอบ |
| 8 ROI | `step1/05_draw_roi.py` | `step1/output/05_roi/roi.json` | ✅ ครบ 99 กล้อง (ข้ามกล้อง 301) |
| 9–11 นับรถ → density | `step1/06_count_density.py` | `step1/output/06_density/traffic_10min.parquet` | ✅ 71,190 แถว (ดูข้อ 6.1) |
| 1.7 ตารางหลัก | `step1/07_build_fact.py` | `step1/output/07_fact/fact_traffic.parquet` | ✅ 71,190 แถว × 54 คอลัมน์ (ดูข้อ 6.3) |
| 12 Validation ส่วน A | `step1/08_validation_sample.py` | `step1/output/08_validation/validation_labels_counted.xlsx` | ✅ สุ่ม 100 ภาพ + ทีมนับมือครบแล้ว (ดูข้อ 6.2) |
| 12 Validation ส่วน B | `step1/09_validation_eval.py` | `step1/output/09_validation/metrics.csv`, `summary.txt` | ✅ test k 0.59 · MAE 4.1 · ใช้ conf 0.25 ต่อ (ดูข้อ 6.2) |
| A1 ทิศไม่สมดุล / ผันช่อง | `step1/10_a1_contraflow.py` | `step1/output/10_a1/a1_windows.csv`, `summary.txt` | ✅ ไม่มีคู่ผ่านเกณฑ์ผันช่องเต็ม · ดูข้อ 6.4 |
| A2 ฝน | `step1/11_a2_rain.py` | `step1/output/11_a2/summary.txt` | ✅ ภาพรวมไม่เพิ่ม · บางจุดอ่อนไหว (ดูข้อ 6.4) |
| A3 บุคลิกจราจร | `step1/12_a3_cluster.py` | `step1/output/12_a3/a3_clusters.csv` | ✅ k = 4 (silhouette 0.21) |
| A4 / A5 | `step1/13_a4_a5.py` | `step1/output/13_a4_a5/summary.txt` | ✅ ไม่มีความสัมพันธ์มีนัยสำคัญ |
| Pipeline (Prefect) | `flows/pipeline.py` | รันทุกขั้นตั้งแต่ scrape ถึง 13 | ✅ ขั้นที่มีผลแล้วข้ามได้ · `--from NN` / `--force` / `--skip-scrape` · 05 และ 08 เป็นขั้นมือ (ตรวจไฟล์) · ดูวิธีรันใน `step1/README.md` |
| Dashboard | `app/streamlit_app.py` (+ `app/data.py`, `app/pages/0–6`) | อ่าน output 01, 04, 05, 07, 09–13 (ไม่คำนวณใหม่) | ✅ 7 หน้า: สรุปผล · ความหนาแน่น · A1 · A2 · A3 · A4–A5 · คุณภาพข้อมูล · หัวข้อเป็นข้อสรุป · แผนที่ 2D (pydeck) + plotly · ธีมสว่าง/มืด |

**ยังไม่ได้ทำ:** สไลด์ / วิดีโอ

**รันทั้ง pipeline:** `python -m pip install prefect` (ครั้งแรก) แล้ว `python flows/pipeline.py` จาก `C:/GoGo-Data`

**รัน dashboard:** `python -m pip install -r app/requirements.txt` (ครั้งแรก) แล้ว `python -m streamlit run app/streamlit_app.py` จาก `C:/GoGo-Data` · หน้าคุณภาพข้อมูลแท็บภาพตัวอย่างต้องมีโฟลเดอร์ `cctv_images/` (ไม่อยู่ใน git)

**พิกัดกล้อง:** `cctv_info.csv` (ราก repo · 100 กล้อง · ตัดคอลัมน์ IP ออกแล้ว) · ถ้าจะรัน OSM ใหม่: `python web-scrape/OpenStreetMap/osm.py --cameras cctv_info.csv`

---

## 2. เตรียมเครื่อง (ครั้งแรก)

```bash
git clone https://github.com/ice121149/GoGo-Data.git
cd GoGo-Data
python3 -m venv .venv
source .venv/bin/activate          # ต้องรันบรรทัดนี้ทุกครั้งที่เปิด Terminal ใหม่
pip install -r step1/requirements.txt
python -m playwright install chromium   # ใช้เฉพาะตอน scrape BMA-Rain ใหม่
```

* **ภาพดิบ `cctv_images/` ไม่อยู่ใน GitHub** (1.6 GB) ให้โหลดจาก Google Drive ของวิชา แล้ววางไว้ที่ `cctv_images/<camera_id>/*.jpg` ในโฟลเดอร์ repo
* **ไม่ต้องรัน YOLO ใหม่** เพราะ `detections.parquet` อยู่ใน repo แล้ว
* ขั้นนับรถ (ขั้น 9–11) **ไม่ต้องใช้ภาพดิบ** ใช้แค่ `images.parquet` + `detections.parquet` + `roi.json` + `camera_audit.csv` ส่วนงานที่ต้องดูภาพ (validation, แก้ ROI) ต้องมี `cctv_images/`
* ถ้า Terminal ขึ้น `(base)` ของ conda แล้วเจอ `No module named 'cv2'` แปลว่ายังไม่ได้ `source .venv/bin/activate`

---

## 3. ไฟล์ที่ต้องใช้ทำต่อ (ข้อมูลหลัก 4 ไฟล์)

| ไฟล์ | 1 แถว = | คอลัมน์ที่ใช้บ่อย |
| --- | --- | --- |
| `step1/output/01_parse_qc/images.parquet` | 1 ภาพ | `path`, `camera_id`, `slot`, `quality_flag`, `light` (day/twilight/night), `day_type` (weekday/weekend), `date`, `hour` |
| `step1/output/04_detect/detections.parquet` | 1 กรอบที่ YOLO เจอ | `path`, `camera_id`, `slot`, `cls_name`, `vehicle_group` (two_wheel/four_plus/other), `conf`, `bx`, `by` (จุดล้อแตะถนน), `img_w`, `img_h` |
| `step1/output/04_detect/processed.parquet` | 1 ภาพที่รัน YOLO แล้ว | ใช้แยก "ภาพที่ไม่เจอรถ (= 0 คัน)" กับ "ไม่มีภาพ (= NaN)" |
| `step1/output/05_roi/roi.json` | 1 กล้อง | `regions[].name` (road / junction / toward / away), `regions[].points` (พิกัด pixel), `img_w`, `img_h` |
| `step1/output/02_camera_audit/camera_audit.csv` | 1 กล้อง | `view_type`, `direction_in_out`, `pair_id`, `lanes_per_dir`, `usable`, `issues` |

---

## 4. ข้อตกลงที่ใช้แล้ว (ทำต่อให้ตรงกัน)

* **เวลา:** ใช้เวลาจากชื่อไฟล์ (`ts`) ไม่ใช่เวลาบน overlay ของภาพ (บางกล้องคลาด 5–10 นาที กล้อง 212, 556 นาฬิกาผิดทั้งปี) · `slot` = **ปัดลง** เป็นช่อง 10 นาที
* **ใช้เฉพาะภาพ `quality_flag == "ok"`** (ตัด frozen 550, placeholder 537, glitch 35 ภาพ)
* **ช่องเวลาที่ไม่มีภาพให้เป็น NaN ห้ามเติม 0** (0 = ถนนโล่ง) · ภาพที่อยู่ใน `processed.parquet` แต่ไม่มีกรอบ = 0 คันจริง
* **class:** นับรถจาก `vehicle_group` เท่านั้น (`two_wheel` = bicycle + motorcycle / `four_plus` = car, bus, truck, **train**) เพราะ YOLO ชอบทายรถ SUV/รถเมล์มุมสูงเป็น train · `other` (person ฯลฯ) ไม่นับ
* **conf threshold:** เริ่มที่ 0.25 (YOLO เก็บไว้ถึง 0.1) แล้วปรับด้วยผล validation
* **ROI:** เช็กจุด (`bx`, `by`) ว่าอยู่ใน polygon ไหน (`cv2.pointPolygonTest` หรือ `matplotlib.path.Path`) · ถ้า `img_w`/`img_h` ของภาพไม่ตรงกับใน `roi.json` ให้ปรับพิกัดตามสัดส่วน (กล้อง 395 ภาพ 348×261)
* **ขาเข้า = มุ่งเข้าใจกลางเมือง** · กรอบ `toward` = รถวิ่งเข้าหากล้อง (ฝั่งขวาของภาพ เพราะไทยขับชิดซ้าย) / `away` = วิ่งออกจากกล้อง
* **กล้องคู่ 8 คู่ (ใช้ใน A1):**

| คู่ | ขาเข้า | ขาออก | ถนน |
| --- | --- | --- | --- |
| P1 | 137 | 136 | ลาดพร้าว (ใกล้บิ๊กซี) |
| P2 | 176 | 177 | พหลโยธิน (สวนจตุจักร) |
| P3 | 178 | 179 | พหลโยธิน (รพ.พญาไท) |
| P4 | 224 | 225 | รัชดาฯ (ศาลอาญา) |
| P5 | 126 | 127 | รัชดาฯ ซอย 30 |
| P6 | 1132 | 1078 | เจริญนคร (วัดสุวรรณ) |
| P7 | 70 | 1361 | สามเสน (ธปท.) |
| P8 | 233 | 1063 | ถนนข้างพระตำหนักจิตรลดาฯ |

---

## 5. เรื่องที่ยังค้าง / ต้องระวัง

* **กล้อง 233 (คู่ P8)** เห็นรถสองทิศ ROI แบ่งเป็น `away` / `toward` → ✅ ตัดสินแล้ว 5 ธ.ค.: `toward` = in, `away` = out (อนุมานจาก OSM: กล้องหันเหนือบน ถ.พระราม 5 — คลองอยู่ซ้าย คูวังอยู่ขวา แยก ถ.พระวรุณมรรคาอยู่ข้างหน้า ~35 ม.; ตรงกับคำอธิบายกล้อง 233 "มาจากแยกราชวิถี" = ลงใต้ = ขาเข้า)
* กล้อง 150, 256, 939 แยกทิศไม่ชัด ROI เป็น `road` กรอบเดียว (ใช้กับ A2/A3 ได้ ไม่ใช้ใน A1)
* ROI 66 กล้องเป็นร่าง (`source = claude_draft`) 33 กล้องคนในทีมตรวจแล้ว (`checked`) ดูภาพตรวจได้ที่ `step1/output/05_roi/preview/`
* **YOLO นับมอเตอร์ไซค์ได้น้อยกว่าความจริง** และกลางคืนเจอรถแค่ครึ่งหนึ่งของกลางวัน → ต้องวัดค่า k (YOLO ÷ นับมือ) แยกตามสภาพตอน validate (ดูหัวข้อ "จุดเสี่ยง" ใน `GoGo Data v2.md`)
* กล้องที่ค้างบ่อย (coverage ~80%): 150, 206, 938, 939 · กล้อง 169, 500, 630 มีภาพ glitch (630 ตัวจับยังจับไม่ได้)
* เครื่องมือวาด ROI บนหน้าเว็บ (`05_roi_web.py`, `05_merge_roi.py`) **ไม่อยู่ใน GitHub** ถ้าต้องแก้ ROI ให้ขอไฟล์จาก Ice หรือใช้ `05_draw_roi.py` (หน้าต่าง OpenCV อาจค้างบน Mac)

---

## 6. ขั้นต่อไป (เรียงตามความสำคัญ)

### 6.1 นับรถใน ROI → ตาราง density (ขั้น 8.5–11) ← ทำก่อน ทุกการวิเคราะห์ต้องใช้

ข้อเสนอ: เขียน `step1/06_count_density.py` → `step1/output/06_density/traffic_10min.parquet`

1. โหลด `detections` → กรอง `vehicle_group != "other"` และ `conf >= 0.25`
2. เช็ก (`bx`, `by`) ว่าอยู่ใน ROI ไหนของกล้องนั้น → ได้คอลัมน์ `region` (ไม่อยู่ในกรอบไหน = ทิ้ง)
3. **static filter** ตัดรถจอด: กรอบที่ IoU > 0.8 กับกรอบในภาพก่อนหน้าของกล้องเดียวกัน ติดกันเกิน 6 ช่อง (1 ชั่วโมง) = รถจอด
4. รวมต่อ `camera_id × region × slot`: `n_two_wheel`, `n_four_plus`, `pcu` (2 ล้อ 0.5 / รถยนต์ 1 / bus, truck 2.5)
5. สร้างตารางช่องเวลาครบทุกช่อง (06:00–20:50 × 7 วัน) ช่องที่ไม่มีภาพ ok = NaN
6. `density = pcu ÷ P95 ของกล้อง+region นั้น` และ `density_smooth` = rolling median 3 ช่อง (ทางแยกใช้ 6 ช่อง)
7. ใส่ `direction` (in/out) จาก `camera_audit.direction_in_out` (กรอบ road) หรือจากชื่อกรอบ (toward/away) และ `pair_id`

**✅ เสร็จแล้ว 5 ธ.ค. (LittleKidz):** `step1/06_count_density.py` → `step1/output/06_density/traffic_10min.parquet` (+ `.csv`, `summary.txt`) · 71,190 แถว = 99 กล้อง × 113 region × 630 ช่อง · รถอยู่ใน ROI 70.9% · static filter ตัด 1.1% · NaN 5.1% (27/08 = 20%) · `slot` เป็น tz-aware Asia/Bangkok
ตัดสินระหว่างทำ: static = สายคันเดิม ≥ 7 ช่อง (ตัดทั้งสาย) · PCU `train` = 1.0 · กล้อง 301 ตัดออก (ไม่มี ROI) · ตัดช่อง 21:00 (มีภาพแค่ครึ่งเดียว) · กล้อง 233 `toward` = in / `away` = out (แก้แล้ว 5 ธ.ค. รัน density ใหม่ — ค่าอื่นไม่เปลี่ยน) · กรอบ `toward`/`away` ของกล้องอื่นยังไม่ใส่ direction · ป้าย in/out ของ P1, P2, P4, P5 เทียบคำอธิบายกล้อง ("รถมาจาก… มุ่งหน้า…") กับแผนที่แล้ว **สอดคล้องกันทุกคู่ ไม่แก้ป้าย** — peak ที่ดูผิดรูปแบบ (เช่น ขาเข้า peak 18:00) ให้อธิบายเป็นผลใน A1 (ความเห็น: คิวรถสะสมจากแยกถัดไป)

### 6.2 Validation (ขั้น 12) — ทำคู่กันได้

1. สุ่ม 100 ภาพแบบแบ่งกลุ่ม (กลางวัน / กลางคืน / ฝนตก / รถแน่น อย่างละ 25) กระจายหลายกล้อง
2. วาดกรอบจาก `detections.parquet` ทับภาพ + วาด ROI แล้วนับมือเฉพาะใน ROI: จด `missed` (YOLO ไม่เจอ) และ `false` (ตีผิด/รถจอด)
3. แบ่ง tune 60 / test 40 **แยกตามกล้อง** · คำนวณ `k = YOLO ÷ จำนวนจริง` แยกตามสภาพ + bootstrap · รายงาน MAE และ k ของชุด test ในวิดีโอ

**✅ ส่วน A เสร็จ 5 ธ.ค.:** `step1/08_validation_sample.py` → `step1/output/08_validation/`
* กลุ่มไม่ทับกัน ไล่ลำดับ: `rain` (bma_rain_level ≠ dry) → `dense` (congestion_level = high ใน region ใดก็ได้) → `night` → `day` (dry + ไม่แน่น) · ตัด twilight · seed 42 · กล้องละ ≤ 3 ภาพ
* ได้ 100 ภาพ / 66 กล้อง · tune 60 (41 กล้อง) / test 40 (25 กล้อง) · กลุ่มละ 15/10 · ไม่มีกล้องอยู่ทั้ง 2 ชุด · แบ่ง `batch` 1–4 ให้ทีมนับ
* `sheets/Vxxx.jpg`: ซ้าย = ภาพ + ROI (ใช้นับ) / ขวา = ROI + กรอบ YOLO มีเลข (เขียว 4 ล้อ+, ฟ้า 2 ล้อ, ส้ม static, เทา conf 0.10–0.25)
* `yolo_two_wheel/four_plus` = กรอบใน ROI, conf ≥ 0.25, ไม่ static (นับแบบเดียวกับ 06)
* กติกานับ: นับรถทุกคันใน ROI รวมรถจอด · รอไฟแดง = รถปกติ · รถจอดมีกรอบ → `parked_ids` / ไม่มีกรอบ → `parked_no_box` (ไม่ใส่ `missed`) · กรอบซ้ำคันเดียว → `false_ids` แค่อันส่วนเกิน · ช่องว่าง = 0 (ยกเว้น `manual_*` ต้องกรอก)
* **ไฟล์ที่นับแล้ว:** `validation_labels_counted.xlsx` (สำเนาจาก Downloads) · แท็บ `Batch1–4` แต่ละแท็บมีครบ 100 แถวแต่ filter ไว้ → **ต้องดึงเฉพาะแถว batch = N จากแท็บ BatchN** · แท็บ `labels` ว่าง (ไม่ใช้) · `validation_labels.xlsx` = แม่แบบว่าง (รัน 08 ใหม่จะเขียนทับแค่ไฟล์นี้)
* ข้อสังเกต: `unsure` = 1 มี 32 ภาพ · note "ภาพแตก" 3 ภาพ (V011, V018, V031) ทั้งที่ QC ผ่าน · `manual = yolo − false + missed + parked_no_box` ตรง 45/100 (ส่วนใหญ่ ±1–2) · ภาพที่ควรตรวจซ้ำ: V082 (−10), V070 (+6), V074 (−5), V034 (+5) · ค่าใน `false_ids` บางช่องเป็น "3.0" ต้อง parse
* ผลดิบเบื้องต้น ΣYOLO/Σmanual: day 0.57 · dense 0.63 · rain 0.49 · night 0.37 → YOLO นับขาดทุกกลุ่ม หนักสุดกลางคืน/ฝน

**✅ ส่วน B เสร็จ 5 ธ.ค.:** `step1/09_validation_eval.py` → `step1/output/09_validation/` (รัน ~3 นาที · system python)
* ผลหลัก (conf 0.25 · ทุกภาพ): **test k 0.59 [0.46, 0.77] · MAE 4.1** · ทั้ง 100 ภาพ k: day 0.59 · night **0.37** · rain 0.50 · dense 0.64 · precision 0.91–0.98 แต่ recall ~0.5 → YOLO **มองไม่เห็นรถ** ไม่ใช่ตีผิด · ตัด unsure (68 ภาพ) → k 0.69, MAE 3.2
* conf sweep: ยิ่งต่ำยิ่งดี · 0.10 → test MAE 3.35, k 0.89 · **ตัดสินใจใช้ 0.25 ต่อ ไม่แก้ 06/07** เพราะกรอบ 0.10–0.25 ทีมไม่ได้ตรวจ (ดูภาพ V028/V064 แล้วส่วนใหญ่เป็นรถจริง แต่มีกรอบซ้อน) → รายงานเป็น sensitivity
* **สำหรับ A2:** กลุ่ม rain มีภาพกลางคืนปน 6 + twilight 1 · เทียบเฉพาะกลางวัน ฝน k 0.54 vs แห้ง 0.59 = 91% → ฝนกระทบการนับน้อย ตัวหลักคือ **กลางคืน** · ควรใส่เป็นข้อจำกัด / ปรับด้วย k
* หมายเหตุ: มี twilight 3 ภาพหลุดมาในตัวอย่าง (dense 2, rain 1) แม้ 08 จะตั้งใจตัด · คอลัมน์ `counter` เปลี่ยนชื่อเป็น A–D แล้ว (repo public · ต้นฉบับอยู่ที่ Downloads)

**แผนส่วน B (ที่ทำไปแล้ว):**
1. truth = manual − n(parked_ids) − parked_no_box · YOLO = yolo_two_wheel + yolo_four_plus
2. ต่อกลุ่ม × split: MAE, bias, k = ΣYOLO/Σtruth, recall ≈ (YOLO−false)/truth, precision ≈ (YOLO−false)/YOLO · bootstrap 2,000 รอบแบบ **สุ่มรายกล้อง** → 95% CI · ทำ 2 แบบ: ทั้งหมด / ตัด unsure
3. conf sweep 0.10–0.40 (ใช้ static flag เดิมจากรอบ 0.25, กรอบ < 0.25 = ไม่ static) → เลือกบน tune รายงานบน test · **ยังไม่แก้ 06/07**
4. output: `metrics.csv`, `conf_sweep.csv`, `per_image.csv`, `scatter_by_stratum.png`, `summary.txt` (รวมผลกระทบต่อ A2: k ฝนต่ำ → ผลฝนต่อ density ถูกประเมินต่ำ)

### 6.3 รวมข้อมูลอากาศและข้อมูลเสริม (หัวข้อ 1.7)

ฝนรายชั่วโมงจาก Open-Meteo: ค่าแถว HH:00 = ฝนของ**ชั่วโมงก่อนหน้า** → slot 14:10 ต้องจับกับแถว 15:00 (ปัดขึ้น) และใช้ `timezone=Asia/Bangkok` · คอลัมน์ segmentation ตามหัวข้อ 2 ใน `GoGo Data v2.md`

**✅ เสร็จ 5 ธ.ค. (commit 6f73db7):** `step1/07_build_fact.py` → `step1/output/07_fact/fact_traffic.parquet` (+ `.csv`, `summary.txt`) · 71,190 แถว × 54 คอลัมน์ · ฝนหลักของ A2 = **BMA** (`bma_rain_level` dry/light/moderate_heavy, สถานีใกล้สุด) เพราะ Open-Meteo บอกฝน 66% ของช่อง แต่ BMA วัดได้ 2.9% · `rain_level` (Open-Meteo) เก็บไว้ตรวจซ้ำ · `road_class` eligible = lanes_per_dir ≥ 3 และสองทิศ — กล้องคู่ไม่ใช้ oneway ของ OSM (OSM วาดถนนมีเกาะกลางเป็น 2 เส้น) → P1–P6, P8 eligible / P7 ไม่ (ต้องเขียนเป็นสมมติฐานในสไลด์ A1) · Traffy นับใหม่รัศมี 500 ม. จากกล้องเรา · รายละเอียดใน `07_fact/summary.txt`

### 6.4 วิเคราะห์ A1–A5 → dashboard → สไลด์ → วิดีโอ

ตามหัวข้อ 3 และ 5–6 ใน `GoGo Data v2.md` · **✅ A1–A5 เสร็จ 5 ธ.ค.** (รายละเอียด script ใน `step1/README.md`)

* **เปลี่ยนโจทย์หลัก (ตกลง 5 ธ.ค.):** จาก "ถนนไหนควรผันช่อง" → **"ทิศไหนแน่นกว่ากัน ช่วงไหน และควรจัดการระดับไหน"** ผันช่องเป็นแค่หนึ่งมาตรการ (`action_level` high/medium/low)
* **A1:** sanity "ขาเข้าแน่นเช้า ขาออกแน่นเย็น" ผ่านแค่ P1, P8 · **ตรวจแล้วป้ายทิศ/ROI ถูก** (คำอธิบายกล้อง BMA "มาจาก X มุ่งหน้า Y" + แผนที่ ตรงครบ 16 กล้อง · ไฟหน้ารถกลางคืนใน ROI ของ 224/225/126/127 วิ่งเข้าหากล้อง) และ P4/P5 (รัชดาฯ 2 จุด) ให้ผลเหมือนกัน → น่าจะเป็นรูปแบบจริง (ย่านรัชดา–ลาดพร้าว–จตุจักรเป็นแหล่งงานเอง) · ไม่มีคู่ผ่านเกณฑ์เต็ม · เกณฑ์ผ่อน: P6 เจริญนคร ขาออก 12:30–13:00, 14:30–15:30 และ P8 พระราม 5 ขาออก ~15:40–16:10 (รถน้อยมาก) → medium · เกณฑ์ไม่สมดุล 2 เท่าเห็นทุกคู่ (เช่น P1 ขาเข้า 07:00–10:00) แต่ความมั่นใจส่วนใหญ่ low–medium เพราะรถต่อภาพแค่ 1–7 คัน
* **A2:** ฝนไม่ได้ทำให้ density ทั้งเมืองเพิ่ม (Wilcoxon raw/k-adjusted/day-only p > 0.1 · OLS raw β −0.03 ถึง −0.05 = ลดเล็กน้อย, k-adjusted ไม่มีนัยสำคัญ) · Open-Meteo ให้ +0.04 (p < 0.001) แต่ป้ายฝนเกินจริง ใช้เป็น robustness เท่านั้น · 10 จุดอ่อนไหวสุด Δ +0.13 ถึง +0.23 ทิศเดียวกันทุกแบบ (230 พระราม 5, 529 บรมราชชนนี, 256 เพชรบุรี, 170 พหลโยธิน, 186 รัชดาฯ …) · Traffy น้ำท่วมไม่สัมพันธ์กับ Δ (p 0.36) · lag ไม่เห็นรถค้างหลังฝนหยุดชัดเจน
* **A3:** k = 4 (silhouette 0.21 = โครงสร้างอ่อน): midday-plateau 42 / PM-build 28 / AM-peak 17 / PM-sharp 12 กล้อง · POI ไม่ต่างกันระหว่างกลุ่ม (Kruskal-Wallis p > 0.08 ทุกตัว) → ตั้งชื่อตามรูปทรงเวลา ไม่ใช่ประเภทย่าน
* **A4:** ρ(Δ ช่วงรับส่งนักเรียน, n_school) +0.07 ถึง +0.16 ไม่มีนัยสำคัญ (วันหยุด 2 วันมีฝนทั้งคู่ → ข้อสังเกตเท่านั้น) · **A5:** ρ(peak density, Traffy) traffic +0.02 / road +0.18 (p 0.07) / ทั้งหมด +0.13 → ไม่ยืนยันกัน ระบุเป็นข้อจำกัด
* **✅ dashboard (Streamlit 7 หน้า) · ✅ pipeline (Prefect ดูข้อ 6.5) · ถัดไป:** สไลด์ → วิดีโอ → ส่งงาน (Drive ตั้ง "anyone with link: viewer" · ส่งลิงก์ใน MCV · โพสต์ Discord #project-showroom) กำหนดส่ง อา. 6 ธ.ค.

### 6.5 Pipeline end-to-end (Prefect) — ✅ เสร็จ 5 ธ.ค.

`flows/pipeline.py` ห่อสคริปต์เดิมผ่าน subprocess (ไม่แก้สคริปต์เดิม) · ลำดับ: Scrape (OSM → BMA-Rain ‖ Open-Meteo ‖ Traffy) ‖ 01 → 02/03/04 → [05] → 06 → 07 → [08] → 09 ‖ 10–13

* **รันจาก terminal:** `python flows/pipeline.py` (ข้ามขั้นที่มีผลแล้ว) · `--from 07` บังคับรันใหม่ตั้งแต่ขั้นนั้น · `--force` ทุกขั้น (รวม YOLO, scrape) · `--skip-scrape`
* **รันจาก UI:** `prefect server start` (หน้าต่าง 1) + `python flows/pipeline.py --serve` (หน้าต่าง 2 เปิดค้าง) → http://127.0.0.1:4200 → Deployments → `bangkok-pulse` → Run (Custom run ตั้ง `force` / `from_step` / `skip_scrape`)
* **ขั้นมือ:** 05 (วาด ROI) และ 08 (ทีมนับรถ) flow แค่ตรวจว่ามี `05_roi/roi.json` และ `08_validation/validation_labels_counted.xlsx` ถ้าไม่มีจะหยุดและบอกคำสั่ง
* **ตั้งค่าเครื่อง:** Prefect 3.9.6 ใน `C:/anaconda3/python.exe` · profile `local` มี `PREFECT_API_URL=http://127.0.0.1:4200/api` → การรันทุกแบบต้องเปิด `prefect server start` ไว้ (ยกเลิก: `prefect config unset PREFECT_API_URL` จะกลับไปใช้ server ชั่วคราว)
* **ทดสอบแล้ว:** `--from 06 --skip-scrape` และสั่งผ่าน deployment `from_step=7` → Completed · summary.txt/CSV ทุกไฟล์ตรงกับ commit · `traffic_10min.parquet` ไบต์ต่าง (metadata pyarrow) แต่ข้อมูลเหมือนเดิมทุกแถว · dashboard test FAILS: 0 · ยังไม่ได้ทดสอบ `--force` (YOLO + scrape นาน)
* **gotcha:** `prefect deployment run ... -p from_step=7` ถูกแปลงเป็น int แล้วโดนปฏิเสธ → ใช้ `--params '{"from_step":"7"}'` · `--watch` บน Windows ต้องตั้ง `PYTHONIOENCODING=utf-8` ไม่งั้นพิมพ์ภาษาไทยไม่ได้ · Traffy ถ้า prepare ใหม่ต้องมี `~/Downloads/bangkok_2026-08.csv`
* **ตรวจโค้ด 5 ธ.ค. (หลัง pipeline):** `step1/requirements.txt` เพิ่ม matplotlib, scipy, statsmodels, scikit-learn, openpyxl, requests, lxml, playwright (ก่อนหน้านี้ `.venv` ใหม่จะรัน 08–13 และ scraper ไม่ได้) · ตัวเลือกกล้องในหน้าคุณภาพข้อมูลแสดงชื่อถนนแล้ว · ผลตรวจ: compile ทุกไฟล์ผ่าน · pipeline ข้ามทุกขั้น → Completed · dashboard 8 หน้า FAILS: 0

---

## 7. ใช้ Git ร่วมกัน

```bash
git pull --rebase --autostash origin main   # ดึงงานเพื่อนก่อนเริ่มทำ และก่อน push ทุกครั้ง
git add <ไฟล์ที่แก้>
git commit -m "อธิบายสั้น ๆ"
git push
```

* ไฟล์ที่ไม่ขึ้น GitHub (อยู่ใน `.gitignore`): `cctv_images/`, `.venv/`, `*.pt`, `step1/output/_to_delete/`, `04_detect/parts/`, `04_detect/preview/`, `images_raw.parquet`
* GitHub ไม่รับไฟล์ใหญ่เกิน 100 MB ถ้าใหญ่กว่านั้นให้แชร์ผ่าน Drive
* ถ้า push แล้วขึ้น `rejected (fetch first)` = มีคนอื่น push ก่อน ให้ `git pull --rebase --autostash origin main` แล้ว push ใหม่

---

## 8. สิ่งที่ต่างจาก `GoGo Data v2.md` (เปลี่ยนระหว่างทำจริง)

* ช่อง 10 นาทีใช้**ปัดลง** (ไม่ใช่ปัดใกล้สุด) เพราะบางกล้องถ่ายตอน :05/:15 แล้วชนช่องกัน
* ภาพค้างตรวจด้วยความต่างทีละ pixel กับภาพก่อนหน้า (phash ใช้จับภาพ placeholder แทน) · เพิ่ม flag `placeholder` และ `glitch`
* **ห้ามตัดภาพด้วยขนาดไฟล์อย่างเดียว** เพราะภาพฝนตกหนักก็ไฟล์เล็ก
* YOLO ใช้ `yolo11m` + `imgsz 640` (1280 เจอรถน้อยกว่า) + `conf 0.1` เก็บทุก class + นับ train เป็นรถ
* ไม่ mask แถบตัวหนังสือ (ทับถนนช่วงใกล้กล้อง) ให้ ROI หยุดเหนือแถบแทน
* Validation ย้ายมาทำทันทีหลัง YOLO (ไม่ใช่ขั้นสุดท้าย) และแบ่ง tune/test
