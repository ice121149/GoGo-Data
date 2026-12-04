# Open-Meteo — ฝนรายชั่วโมง + เวลาพระอาทิตย์ขึ้น/ตก (1.3)

รันจากโฟลเดอร์ `Project` (ติดตั้งด้วย `pip install -r web-scrape/Open-Meteo/requirements.txt`)

```bash
python3 web-scrape/Open-Meteo/open_meteo.py              # ยิง API + เซฟ raw JSON ทันที (ไม่ถึง 1 นาที)
python3 web-scrape/Open-Meteo/open_meteo.py --from-raw   # สร้างตารางใหม่จาก raw ที่เซฟไว้ ไม่ยิง API ซ้ำ
```

**ต้องมีก่อน:** ไฟล์พิกัดกล้อง สคริปต์หาให้เองตามลำดับนี้:
1. CSV ที่มีคอลัมน์ lat ใน `cctv_images/`
2. ถ้าไม่เจอ ใช้ `web-scrape/OpenStreetMap/output/osm_features.csv` ซึ่งอยู่ใน repo แล้ว (มี lat, lon ครบ 100 กล้อง)

ถ้าจะใช้ไฟล์อื่น ให้ใส่ `--cameras path/to/file.csv`

```
Open-Meteo/
├── open_meteo.py, README.md, requirements.txt
└── output/
    ├── raw/*.json                    response ดิบจาก API
    ├── weather_om.parquet / .csv     1 แถว = กล้อง × ชั่วโมง
    ├── rain_summary.csv              ฝนตกวันไหน กี่ครั้ง กี่ชั่วโมง
    └── rain_events.csv               ช่วงฝนตก (เริ่ม–หยุด) ใช้ทำ lag ใน A2
```

## สิ่งที่สคริปต์ทำ

- ปัดพิกัดกล้อง 2 ตำแหน่ง (ราว 1 กม.) เพื่อ dedupe แล้วยิง request แบบหลายจุดในครั้งเดียว
- ดึง `precipitation`, `rain`, `showers` รายชั่วโมง และ `sunrise`, `sunset` รายวัน ของวันที่ 24–31 ส.ค.
  - วันที่ 24 ดึงเผื่อไว้ เพื่อให้ค่า lag ตอนเช้าวันที่ 25 ถูก
- ใส่ `timezone=Asia/Bangkok` และตรวจว่าได้ +7 จริง (ถ้าลืมจะได้เวลา UTC ที่เลื่อนไป 7 ชม.)
- เซฟ raw JSON ไว้ทันที
- ตรวจว่ามีข้อมูลครบ 7 วัน × 24 ชม. ทุกกริด และไม่มี NaN แล้วพิมพ์ผลตรวจออกมา
- ถ้า API แบบ historical forecast ใช้ไม่ได้ ให้ลอง `--source archive` (ERA5 กริดหยาบกว่า)

## `weather_om.parquet`

| คอลัมน์ | ความหมาย |
| --- | --- |
| `camera_id` | รหัสกล้อง (ตรงกับ step1) |
| `grid_id`, `grid_lat`, `grid_lon` | กริดของโมเดลที่กล้องนั้นตกอยู่ |
| `hour_end` | เวลาท้ายชั่วโมง: แถว 15:00 = ฝนที่ตก 14:00–15:00 |
| `rain_mm` | = `precipitation` ไม่ใช้ `rain` เพราะ `rain` ไม่รวม `showers` ซึ่งเป็นฝนฟ้าคะนองที่ กทม. เจอเป็นส่วนใหญ่ |
| `rain_level` | dry (< 0.1) / light (0.1–2.5) / moderate_heavy (> 2.5 มม./ชม.) |
| `rain_prev_1h` | ฝนของชั่วโมงก่อนหน้า |
| `hours_since_rain` | จำนวนชั่วโมงนับจากชั่วโมงล่าสุดที่ฝนตก (ชั่วโมงที่กำลังตก = 0) |
| `rain_phase` | dry / during / after_0_1h / after_1_3h (A2) |
| `sunrise`, `sunset` | เวลาจริงของแต่ละวัน |

## ใช้ตอนรวม fact_traffic (1.7)

```python
import sys; sys.path.insert(0, "web-scrape/Open-Meteo")
from open_meteo import attach_weather
fact = attach_weather(traffic_10min)   # ต้องมีคอลัมน์ camera_id, slot
```

`attach_weather()` ทำ 2 อย่าง:
- ปัด slot ขึ้นเป็นชั่วโมงให้เอง เช่น slot 14:10 / 14:20 / 14:50 → ใช้แถว 15:00
- ใส่ `light` (day / twilight / night โดย twilight คือช่วง ±30 นาทีรอบ sunrise และ sunset) จากเวลาจริง แทนค่าประมาณใน `step1/utils.py`

ทดสอบกับ `images.parquet` แล้ว ได้ครบทั้ง 61,319 แถว ไม่มีแถวที่จับคู่ฝนไม่ได้
