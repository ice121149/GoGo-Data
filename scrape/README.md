# Scrape — ข้อมูลเสริมจากภายนอก

รันจากโฟลเดอร์ `Project` (ติดตั้งด้วย `pip install -r scrape/requirements.txt`)

```bash
python3 scrape/osm.py        # 1.5 OpenStreetMap: สถานที่รอบกล้อง + จำนวนเลน (~1–3 นาที)
python3 scrape/cameras.py    # 1.2 ตรวจพิกัดกล้อง + รวมกับ camera_audit.csv (+ เลน/ชื่อถนนจาก osm ถ้ารัน osm.py แล้ว)
python3 scrape/open_meteo.py # 1.3 Open-Meteo: ฝนรายชั่วโมง + sunrise/sunset (ต้องรัน cameras.py ก่อน)
```

ไฟล์พิกัดกล้อง (CSV "Locations of the 100 selected CCTV cameras" จาก Drive ของวิชา) วางไว้ใน `cctv_images/` แล้ว `osm.py` / `cameras.py` จะหาให้เอง หรือระบุด้วย `--cameras` / `--raw`

ผลลัพธ์ของแต่ละ script อยู่ใต้ `scrape/output/<ชื่อแหล่ง>/` และเก็บข้อมูลดิบไว้ใน `raw/` เผื่อเว็บล่มหรือเปลี่ยน API ก่อนวันส่ง

```
scrape/
├── osm.py, cameras.py, open_meteo.py, README.md, requirements.txt
└── output/
    ├── osm/                    ← จาก osm.py
    │   ├── osm_features.parquet, osm_features.csv
    │   └── raw/osm_pois.json, raw/osm_roads.json
    ├── cameras/                ← จาก cameras.py
    │   └── cameras.csv, cameras_issues.csv, pair_check.csv
    └── open_meteo/             ← จาก open_meteo.py
        ├── weather_om.parquet, rain_summary.csv, rain_events.csv
        └── raw/*.json
```

## `osm.py` — OpenStreetMap (Overpass API)

**ต้องมีก่อน:**
- ไฟล์พิกัดกล้อง (CSV ที่มีคอลัมน์ camera id, lat, lon) ใน `cctv_images/` (หาให้อัตโนมัติ) หรือระบุเองด้วย `--cameras path/to/file.csv`
- `step1/output/02_camera_audit/camera_audit.csv` (ใช้รายชื่อกล้อง 100 ตัว และเทียบจำนวนเลนที่นับจากภาพ)

**วิธีทำ:** ยิง Overpass 2 ครั้ง (สถานที่ทั้งหมด และถนนสายหลักทั้งหมดในกรอบที่ครอบทุกกล้อง) แล้วคำนวณระยะในเครื่อง ไม่ต้องยิงทีละกล้อง

* รันซ้ำจะใช้ไฟล์ใน `raw/` ไม่ยิงใหม่ ถ้าต้องการดึงใหม่ให้ลบไฟล์ใน `raw/` ก่อน

#### `osm_features.parquet` / `.csv` (1 แถว = 1 กล้อง, 100 แถว)

| คอลัมน์ | ความหมาย |
| --- | --- |
| `camera_id`, `location`, `lat`, `lon` | กล้อง (`location` จาก camera_audit.csv) |
| `n_school` | โรงเรียน/มหาวิทยาลัย/วิทยาลัย ในรัศมี 500 ม. (`amenity=school/university/college`) |
| `n_office` | ออฟฟิศ (`office=*` หรือ `building=office`) |
| `n_mall` | ห้าง (`shop=mall`) |
| `n_retail` | อาคารพาณิชย์/ตึกแถว (`building=retail`) แยกออกจากห้างเพราะย่านเมืองเก่ามีเยอะมาก |
| `n_transit` | สถานีรถไฟ/รถไฟฟ้า (`railway=station`) |
| `n_hospital`, `n_market` | โรงพยาบาล, ตลาด |
| `road_name`, `road_name_en`, `highway` | ถนนสายหลัก (motorway–tertiary) ที่ใกล้กล้องที่สุด |
| `oneway`, `lanes_total`, `lanes_fwd`, `lanes_bwd` | tag ดิบจาก OSM |
| `lanes_per_dir_osm` | จำนวนเลนต่อทิศจาก OSM (ดูวิธีคิดใน `lanes_source`) |
| `lanes_source` | `osm_oneway` (ถนนวาดแยกฝั่ง lanes = ทิศเดียว) / `osm_fwd_bwd` (ใช้ค่าน้อยกว่า) / `osm_total_div2` (lanes รวม 2 ทิศ ÷ 2) / `missing` |
| `lanes_per_dir_audit` | จำนวนเลนที่นับจากภาพ (คัดมาจาก camera_audit.csv) |
| `road_dist_m`, `osm_way_id` | ระยะจากกล้องถึงถนน และ id ของถนนใน OSM |

* สถานที่ชื่อเดียวกันในรัศมีเดียวกันนับครั้งเดียว (สถานที่ใหญ่มักวาดเป็นทั้งจุดและพื้นที่)
* A1: ใช้ `lanes_per_dir_audit` เป็นหลัก ใช้ `lanes_per_dir_osm` เติมกล้องที่ยังไม่ได้นับ
* A3, A4: ใช้ `n_*` อธิบายกลุ่มและดูผลของโรงเรียน

**หลังรัน ให้ดูสรุปที่พิมพ์ออกมา:**
- `road_dist_m > 50` → ถนนที่ใกล้สุดอาจเป็นถนนตัดผ่านตรงแยก ไม่ใช่ถนนที่กล้องถ่าย ให้เทียบ `road_name` กับ `location`
- จำนวนเลน OSM ไม่ตรงกับที่นับจากภาพ → ให้คนวาด ROI ตัดสิน
- ข้อมูลเลนใน OSM ไม่ค่อยแม่น (บางเส้นวาดเป็นทางเดียว 1 เลน) ใช้ค่าจากภาพเป็นหลัก

## `cameras.py` — ตรวจพิกัดกล้อง (1.2)

**ต้องมีก่อน:** ไฟล์พิกัดของวิชา (หาใน `cctv_images/` ให้เอง หรือ `--raw path.csv`) และ `step1/output/02_camera_audit/camera_audit.csv`

**สิ่งที่ตรวจ:**
- camera_id ซ้ำหรือว่าง
- พิกัดหาย, lat/lon สลับกัน (ถ้าสลับจะแก้ให้เอง), อยู่นอกกรอบ กทม. (lat 13.5–14.0, lon 100.3–100.95)
- กล้องที่มีพิกัดแต่ไม่มีภาพ และกล้องที่มีภาพแต่ไม่มีพิกัด
- คู่กล้องใน audit ต้องเป็น in คู่กับ out และอยู่ห่างกันไม่เกิน 300 ม.
- กล้องที่อยู่ห่างกันไม่เกิน 150 ม. แต่ไม่ได้จับคู่ไว้ (อาจเป็นคู่ที่หลุดไป)

**`cameras.csv`** (1 แถว = 1 กล้อง) มีคอลัมน์:
- `camera_id`, `location`, `view_desc`, `lat`, `lon`
- `coord_flag`: ok / swapped_fixed / outside_bkk / missing
- `pair_id`, `direction` (จาก `direction_in_out`), `view_type`, `usable`
- `lanes_per_dir` และ `lanes_from`: เลนที่นับจากภาพใน audit ใช้ก่อน ถ้าไม่มีจะใช้ `lanes_per_dir_osm` จาก osm.py (`image` / `osm` / `missing`)
- `road_name`: จาก OSM ถ้ามี `scrape/output/osm/osm_features.parquet`
- `n_ok`, `coverage_pct`
- `dist_center_km`, `bearing_from_center`

**นิยามขาเข้า:** ขาเข้าคือทิศที่รถวิ่งเข้าหาอนุสาวรีย์ประชาธิปไตย (กม. 0) ใช้ `bearing_from_center` ช่วยตัดสินได้ เช่น ถ้ากล้องอยู่ทางเหนือของศูนย์กลาง (ประมาณ 0°) รถที่วิ่งลงใต้คือขาเข้า

## `open_meteo.py` — ฝนรายชั่วโมง (1.3)

**ต้องมีก่อน:** `scrape/output/cameras/cameras.csv`

สิ่งที่สคริปต์ทำ:
- ปัดพิกัด 2 ตำแหน่งเพื่อ dedupe แล้วยิง request แบบหลายจุดในครั้งเดียว
- ใส่ `timezone=Asia/Bangkok` และตรวจว่าได้เวลา +7 จริง
- ดึงข้อมูลวันที่ 24–31 ส.ค. โดยเผื่อวันที่ 24 ไว้ 1 วัน เพื่อให้ค่า lag ตอนเช้าวันที่ 25 ถูก
- เซฟ raw JSON ไว้ **ทันที** ถ้าต้องสร้างตารางใหม่ให้ใช้ `--from-raw` โดยไม่ต้องยิง API ซ้ำ
- ถ้า API แบบ historical forecast ใช้ไม่ได้ ให้ลอง `--source archive` (ERA5 กริดหยาบกว่า)
- ตรวจว่าทุกกริดมีข้อมูลครบ 7 วัน × 24 ชม. และไม่มี NaN แล้วพิมพ์ผลตรวจออกมา

**`weather_om.parquet`** (1 แถว = กล้อง × ชั่วโมง)

| คอลัมน์ | ความหมาย |
| --- | --- |
| `hour_end` | เวลาท้ายชั่วโมง: แถว 15:00 คือฝนที่ตก 14:00–15:00 |
| `rain_mm` | = `precipitation` (ไม่ใช้ `rain` เพราะไม่รวม `showers` ซึ่งเป็นฝนฟ้าคะนองที่ กทม. เจอเป็นส่วนใหญ่) |
| `rain_level` | dry (< 0.1) / light (0.1–2.5) / moderate_heavy (> 2.5 มม./ชม.) |
| `rain_prev_1h`, `hours_since_rain` | ฝนชั่วโมงก่อน / จำนวนชั่วโมงนับจากชั่วโมงล่าสุดที่ฝนตก |
| `rain_phase` | dry / during / after_0_1h / after_1_3h (ใช้ใน A2) |
| `sunrise`, `sunset` | เวลาจริงของแต่ละวัน |
| `grid_id`, `grid_lat`, `grid_lon` | กริดของโมเดลที่กล้องนั้นตกอยู่ |

**`rain_summary.csv`**: สรุปรายวันว่าฝนตกกี่ชั่วโมง กี่ครั้ง (ทั้งวัน และเฉพาะ 06–21 น.) → ส่งให้ทีมดู

**`rain_events.csv`**: แต่ละช่วงที่ฝนตก มีเวลาเริ่ม เวลาหยุด และสัดส่วนกริดที่ฝนตก ใช้ทำ lag ใน A2

**ตอนรวม fact_traffic (1.7)** ใช้ `attach_weather()`:
- ปัด slot ขึ้นเป็นชั่วโมงให้เอง (14:10 → 15:00)
- ใส่ `light` จาก sunrise/sunset จริงแทนค่าประมาณใน `step1/utils.py`

```python
import sys; sys.path.insert(0, "scrape")
from open_meteo import attach_weather
fact = attach_weather(traffic_10min)   # ต้องมีคอลัมน์ camera_id, slot
```
