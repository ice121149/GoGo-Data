# Scrape — ข้อมูลเสริมจากภายนอก

รันจากโฟลเดอร์ `Project` (ติดตั้งด้วย `pip install -r scrape/requirements.txt`)

```bash
python3 scrape/osm.py        # 1.5 OpenStreetMap: สถานที่รอบกล้อง + จำนวนเลน (~1–3 นาที)
```

ผลลัพธ์ของแต่ละ script อยู่ใต้ `scrape/output/<ชื่อแหล่ง>/` และเก็บข้อมูลดิบไว้ใน `raw/` เผื่อเว็บล่มหรือเปลี่ยน API ก่อนวันส่ง

```
scrape/
├── osm.py, README.md, requirements.txt
└── output/
    └── osm/                    ← จาก osm.py
        ├── osm_features.parquet, osm_features.csv
        └── raw/osm_pois.json, raw/osm_roads.json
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
