# BMA-Rain — ฝนวัดจริงราย 5 นาที จากสถานีวัดฝน กทม. (Playwright)

แหล่งที่ 4 (interactive scraping) · เว็บ: <https://weather.bangkok.go.th/rain/RainHistory> (สำนักการระบายน้ำ กทม.)

```bash
python3 -m venv .venv && .venv/bin/pip install -r web-scrape/BMA-Rain/requirements.txt
.venv/bin/python -m playwright install chromium

.venv/bin/python web-scrape/BMA-Rain/bma_rain.py --limit 1          # ทดสอบ 1 ช่วง 30 นาที
.venv/bin/python web-scrape/BMA-Rain/bma_rain.py                    # ครบ 25–31 ส.ค. (210 ครั้ง ~2 ชม., resume ได้)
.venv/bin/python web-scrape/BMA-Rain/bma_rain.py --from-raw         # parse HTML ดิบใหม่ ไม่เปิดเว็บ
```

`flows/pipeline.py` (Prefect) เรียกสคริปต์นี้ผ่าน subprocess โดยรันหลัง OSM เพราะใช้พิกัดกล้องจาก `osm_features.csv` · ถ้าจะเรียกจากโค้ดเอง: `from bma_rain import run; run(input_path=<csv พิกัดกล้อง>, output_path=<โฟลเดอร์>)`

## ทำไมต้องใช้ Playwright

- เว็บไม่มี API/JSON — ฟอร์มค้นหา POST แล้ว render ตารางทั้งหน้า (DataTables)
- ช่องวันที่เป็น bootstrap-datepicker: ถ้าพิมพ์ค่าลงไปตรง ๆ มันจะเขียน "วันนี้" ทับตอน submit → ต้องสั่งผ่าน `datepicker('update', ...)` ใน browser
- ค้นได้ไม่เกิน 1000 แถวต่อครั้ง (เกินจะขึ้น popup) → ค้นทุกสถานีทีละ 30 นาที (130 สถานี × 6 ช่อง = 780 แถว)
- server ตอบช้า ~30 วินาทีต่อครั้ง · สคริปต์ยิงทีละครั้ง หน่วง 1 วินาที retry 3 ครั้ง และ log ไว้ที่ `output/scrape_log.txt`

## ผลลัพธ์ (`output/`)

| ไฟล์ | 1 แถว = | คอลัมน์ |
| --- | --- | --- |
| `bma_stations.parquet` | 1 สถานี (130) | `station_id` (= รหัสสถานี เช่น `RF.MBR.01`), `rain_id`, `name`, `name_en`, `district`, `district_en`, `lat`, `lon` |
| `bma_rain.parquet` | สถานี × 5 นาที (06:00–21:00, 25–31 ส.ค.) | `station_id`, `ts` (tz Asia/Bangkok), `rain_5m`, `rain_15m`, `rain_30m`, `rain_1h` (มม.) |
| `camera_rain_map.parquet` | 1 กล้อง (100) | `camera_id`, `station_id`, `station_name`, `distance_km` (สถานีใกล้สุด, haversine) |
| `bma_rain_daily.csv` | 1 วัน | สถานีที่รายงาน, สถานีที่ฝนตก, จำนวน record ฝน > 0, ค่าสูงสุด |
| `raw/rain_YYYYMMDD_HHMM.html` | HTML ดิบที่ server ตอบ | **ไม่อยู่ใน GitHub** (zip ไว้ใน Google Drive) |

* พิกัดสถานีมาจาก JSON `datawater` ที่ฝังในหน้าเว็บ (127 สถานี) — 3 สถานี (`RF.BSU.04`, `RF.NKM.03`, `RF.PYT.02`) มีข้อมูลฝนแต่ไม่มีพิกัด → lat/lon = NaN และไม่ใช้ใน `camera_rain_map`
* `camera_rain_map` ใช้พิกัดกล้องจาก `web-scrape/OpenStreetMap/output/osm_features.csv` และเลือกเฉพาะสถานีที่รายงานข้อมูล ≥ 50% ของช่วงเวลา
* ตารางครบทุกสถานี × ทุก 5 นาที: ช่องที่เว็บแสดง `-` หรือไม่มีแถว = **NaN (ไม่เติม 0)**
* วันเวลาในเว็บเป็น พ.ศ. → แปลงเป็น ค.ศ. แล้ว `tz_localize("Asia/Bangkok")`

## ความหมายของค่า (ตรวจแล้ว)

- `rain_5m` ที่เวลา T = ฝนช่วง (T−5, T] · `rain_15m`/`rain_30m`/`rain_1h` = ผลรวมย้อนหลังแบบ rolling
  ตัวอย่าง สนข.มีนบุรี 27/08/2026: 15:50 → 5m = 0.5, 15m = 0.5 · 15:55 → 5m = 0.0, 15m = 0.5
- จับกับช่องเวลาภาพ (slot ปัดลง 10 นาที, slot S ครอบ S..S+10): ฝนของ slot S = `rain_5m`(S+5) + `rain_5m`(S+10)
