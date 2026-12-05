"""
08_validation_sample.py — สุ่ม 100 ภาพสำหรับนับมือ (HANDOFF.md ข้อ 6.2 ส่วน A)

input  : step1/output/01_parse_qc/images.parquet, 04_detect/detections.parquet,
         05_roi/roi.json, 07_fact/fact_traffic.parquet, cctv_images/
output : step1/output/08_validation/
  sheets/<sample_id>.jpg     ภาพซ้าย = ภาพดิบ ×2 / ขวา = ภาพเดียวกันวาด ROI + กรอบ YOLO
  validation_labels.csv/.xlsx  ตารางให้ทีมกรอก (manual_*)
  README_count.txt           วิธีนับ
  summary.txt

กลุ่ม (ไม่ทับกัน ไล่ตามลำดับ): rain (bma_rain_level ≠ dry) → dense (congestion high)
  → night (light night) → day (light day) · twilight ไม่ใช้
กลุ่มละ 25 ภาพ · กล้องละไม่เกิน 3 ภาพ · split tune/test แยกตามกล้อง (~60/40 ในทุกกลุ่ม)
ค่า yolo_* = กรอบ vehicle ใน ROI, conf ≥ 0.25, ไม่ใช่ static (นับแบบเดียวกับ 06_count_density)

ใช้:  python step1/08_validation_sample.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INP = HERE / "output"
OUT = HERE / "output" / "08_validation"
IMG_DIR = ROOT / "cctv_images"

SEED = 42
PER_STRATUM = 25
CAP_PER_CAM = 3
TUNE_SHARE = 0.6
LOW_CONF = 0.10
SCALE = 2
STRATA = ["rain", "dense", "night", "day"]

spec = importlib.util.spec_from_file_location("count06", HERE / "06_count_density.py")
c06 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c06)
CONF = c06.CONF


def load():
    roi = json.loads((INP / "05_roi/roi.json").read_text())
    images = pd.read_parquet(INP / "01_parse_qc/images.parquet",
                             columns=["path", "camera_id", "slot", "quality_flag", "light", "width", "height"])
    images = images[(images.quality_flag == "ok") & images.camera_id.isin(roi.keys())].copy()
    fact = pd.read_parquet(INP / "07_fact/fact_traffic.parquet",
                           columns=["camera_id", "slot", "bma_rain_level", "congestion_level"])
    fact["slot"] = fact.slot.dt.tz_localize(None) if fact.slot.dt.tz is not None else fact.slot
    rank = {"low": 0, "medium": 1, "high": 2}
    per = (fact.assign(cg=fact.congestion_level.map(rank))
           .groupby(["camera_id", "slot"])
           .agg(bma_rain_level=("bma_rain_level", "first"), cg=("cg", "max")).reset_index())
    images = images.merge(per, on=["camera_id", "slot"], how="left")
    det = pd.read_parquet(INP / "04_detect/detections.parquet",
                          columns=["path", "camera_id", "slot", "cls_name", "vehicle_group", "conf",
                                   "x1", "y1", "x2", "y2", "bx", "by", "img_w", "img_h"])
    det = det[det.vehicle_group.isin(["two_wheel", "four_plus"]) & (det.conf >= LOW_CONF)]
    det = c06.assign_region(det, roi)
    det = det[det.region.notna()].copy()
    # static ต้องคิดจากกรอบ conf ≥ CONF ทั้งชุด ให้ตรงกับ 06
    hi = det[det.conf >= CONF]
    det["static"] = False
    det.loc[hi.index, "static"] = c06.static_flag(hi)
    return roi, images, det


def stratify(images):
    s = pd.Series(None, index=images.index, dtype=object)
    rain = images.bma_rain_level.notna() & (images.bma_rain_level != "dry")
    dense = images.cg.eq(2) & ~rain
    s[rain] = "rain"
    s[s.isna() & dense] = "dense"
    s[s.isna() & images.light.eq("night")] = "night"
    s[s.isna() & images.light.eq("day") & images.bma_rain_level.eq("dry") & images.cg.lt(2)] = "day"
    images["stratum"] = s
    return images[images.stratum.notna()]


def sample(pool, rng):
    cams = pool.camera_id.unique()
    cam_split = dict(zip(cams, np.where(rng.random(len(cams)) < TUNE_SHARE, "tune", "test")))
    pool = pool.assign(split=pool.camera_id.map(cam_split))
    picked, used = [], {}
    # กลุ่มที่มีภาพน้อยเลือกก่อน จะได้ไม่โดนเพดานกล้องแย่ง
    order = pool.stratum.value_counts().sort_values().index
    for st in order:
        g = pool[pool.stratum == st].sample(frac=1, random_state=int(rng.integers(1e9)))
        want = {"tune": round(PER_STRATUM * TUNE_SHARE), "test": PER_STRATUM - round(PER_STRATUM * TUNE_SHARE)}
        got = {"tune": 0, "test": 0}
        seen_cam = set()
        for cap_in_stratum in (1, 2, CAP_PER_CAM):  # กระจายกล้องก่อน แล้วค่อยผ่อน
            for i, r in g.iterrows():
                if sum(got.values()) >= PER_STRATUM:
                    break
                if got[r.split] >= want[r.split] or i in picked:
                    continue
                if used.get(r.camera_id, 0) >= CAP_PER_CAM:
                    continue
                if list(pool.loc[picked, "camera_id"][pool.loc[picked, "stratum"] == st]).count(r.camera_id) >= cap_in_stratum:
                    continue
                picked.append(i)
                used[r.camera_id] = used.get(r.camera_id, 0) + 1
                got[r.split] += 1
                seen_cam.add(r.camera_id)
        if sum(got.values()) < PER_STRATUM:
            print(f"  ! {st}: ได้ {got}")
    return pool.loc[picked]


def font(size):
    for f in ["arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


COL = {"four_plus": (0, 230, 0), "two_wheel": (0, 170, 255), "static": (255, 140, 0), "low": (170, 170, 170)}


def draw_sheet(row, roi, dets, path_out):
    raw = Image.open(IMG_DIR / row.path).convert("RGB")
    W, H = raw.size
    big = raw.resize((W * SCALE, H * SCALE), Image.LANCZOS)
    ov = big.copy()
    d = ImageDraw.Draw(ov)
    R = roi[row.camera_id]
    sx, sy = W * SCALE / R["img_w"], H * SCALE / R["img_h"]
    f_small, f_head = font(13), font(15)
    for dd in (d, ImageDraw.Draw(big)):  # ROI ทั้ง 2 ฝั่ง (ซ้ายไม่มีกรอบ YOLO)
        for reg in R["regions"]:
            pts = [(x * sx, y * sy) for x, y in reg["points"]]
            dd.line(pts + [pts[0]], fill=(255, 255, 0), width=2)
            dd.text((pts[0][0] + 3, pts[0][1] + 2), reg["name"], fill=(255, 255, 0), font=f_small)
    labels = []
    for k, r in enumerate(dets.sort_values(["conf"], ascending=False).itertuples(), 1):
        fx, fy = W * SCALE / r.img_w, H * SCALE / r.img_h
        box = [r.x1 * fx, r.y1 * fy, r.x2 * fx, r.y2 * fy]
        if r.conf < CONF:
            d.rectangle(box, outline=COL["low"], width=1)
            continue
        c = COL["static"] if r.static else COL[r.vehicle_group]
        d.rectangle(box, outline=c, width=2)
        tag = str(k)
        tb = d.textbbox((box[0], box[1] - 15), tag, font=f_small)
        d.rectangle(tb, fill=(0, 0, 0))
        d.text((box[0], box[1] - 15), tag, fill=c, font=f_small)
        labels.append(k)
    sheet = Image.new("RGB", (W * SCALE * 2 + 10, H * SCALE + 30), (30, 30, 30))
    sheet.paste(big, (0, 30))
    sheet.paste(ov, (W * SCALE + 10, 30))
    hd = ImageDraw.Draw(sheet)
    hd.text((6, 6), f"{row.sample_id}  cam {row.camera_id}  {row.slot:%a %d/%m %H:%M}  [{row.stratum}]",
            fill=(255, 255, 255), font=f_head)
    hd.text((W * SCALE + 16, 6), "green=4+  blue=2-wheel  orange=parked(removed)  grey=low conf",
            fill=(200, 200, 200), font=f_small)
    sheet.save(path_out, quality=92)


README = """วิธีนับรถ (Validation YOLO) — ทีม GoGo Data
=====================================================
แต่ละภาพใน sheets/ มี 2 ฝั่ง:
  ซ้าย = ภาพ + เส้นเหลือง ROI อย่างเดียว (ใช้นับรถ ไม่มีกรอบบัง)
  ขวา  = ภาพเดียวกัน + ROI + กรอบของ YOLO พร้อมเลขกรอบ (ใช้กรอก false_ids / parked_ids / missed)

1. นับจากภาพซ้าย เฉพาะรถที่ "ล้อ/จุดล่างกลางของคัน" อยู่ในเส้นสีเหลือง (ROI) ทุกเส้นรวมกัน
   - คันที่คร่อมขอบ: ถ้าจุดกลางด้านล่างของคันอยู่ใน ROI = นับ
2. แยก 2 ประเภท
   - manual_two_wheel  = มอเตอร์ไซค์ + จักรยาน (นับคนขี่ 1 คัน = 1)
   - manual_four_plus  = รถเก๋ง กระบะ SUV แท็กซี่ ตุ๊กตุ๊ก รถตู้ รถเมล์ รถบรรทุก
3. รถจอดนิ่ง vs รถรอไฟแดง
   - รถในช่องจราจร (วิ่งอยู่ / หยุดรอไฟแดง / ติดเป็นแถว) = รถปกติ
   - รถจอดนิ่ง = จอดริมฟุตบาท/ไหล่ทาง, ช่องจอดรถ, วินมอเตอร์ไซค์, รถเข็นขายของ, รถเสียข้างทาง
   - ไม่แน่ใจ = ถือว่าเป็นรถปกติ
   รถจอดนิ่งก็ "นับรวม" ใน manual_* ด้วย แล้วจดเพิ่มดังนี้
     มีกรอบ (มีเลข)   -> ใส่เลขกรอบใน parked_ids
     ไม่มีกรอบ        -> ใส่จำนวนใน parked_no_box  (ไม่ต้องใส่ใน missed)
4. ช่องที่กรอกเพิ่ม (ดูภาพฝั่งขวา)
   - false_ids : เลขกรอบสีเขียว/ฟ้าที่ YOLO ตีผิด (ไม่ใช่รถ, กรอบซ้ำคันเดียวกัน, ประเภทผิดไม่ต้องใส่)
                 คั่นด้วยเครื่องหมาย , เช่น 3,7
   - missed    : จำนวนรถ "ปกติ" (ไม่ใช่รถจอด) ใน ROI ที่ YOLO ไม่มีกรอบสีเขียว/ฟ้า
                 (กรอบเทา/ส้มนับเป็น "ไม่เจอ")
   - ถ้าเห็นกรอบส้มอยู่บนรถที่รอไฟแดง ให้เขียนใน note ว่า "ส้มผิด"
   - unsure    : ใส่ 1 ถ้าภาพมืด/เบลอจนนับไม่มั่นใจ
   - note      : อื่น ๆ เช่น "รถบังกันเยอะ", "ฝนเกาะเลนส์"
5. ห้ามแก้คอลัมน์อื่น (sample_id, yolo_*, split ฯลฯ)
6. รถที่บังกันจนมองไม่เห็นเลย ไม่ต้องเดา นับเท่าที่เห็นว่าเป็นคันแยก
7. เวลาเฉลี่ย ~1 นาที/ภาพ ถ้าภาพไหนเกิน 3 นาทีให้ใส่ unsure=1 แล้วข้ามไป

สีกรอบ (ฝั่งขวา): เขียว = 4 ล้อขึ้นไป · ฟ้า = 2 ล้อ · ส้ม = ระบบคิดว่าจอดนิ่ง (ไม่ถูกนับ)
                  เทา = ความมั่นใจต่ำ (< 0.25, ไม่ถูกนับ) · ตัวเลข = เลขกรอบ
yolo_two_wheel / yolo_four_plus = จำนวนกรอบเขียว/ฟ้าในภาพ (ค่าที่ระบบนับได้) ไว้เทียบ
"""

MANUAL_COLS = ["counter", "manual_two_wheel", "manual_four_plus", "parked_ids", "parked_no_box", "false_ids", "missed", "unsure", "note"]


def write_xlsx(lab, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    cols = list(lab.columns)
    ws.append(cols)
    for r in lab.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in r])
    fill = PatternFill("solid", fgColor="FFF2CC")
    for j, c in enumerate(cols, 1):
        cell = ws.cell(1, j)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True)
        if c in MANUAL_COLS:
            cell.fill = PatternFill("solid", fgColor="FFD966")
            for i in range(2, len(lab) + 2):
                ws.cell(i, j).fill = fill
        ws.column_dimensions[cell.column_letter].width = max(10, min(28, len(c) + 2))
    jsheet = cols.index("sheet") + 1
    for i in range(2, len(lab) + 2):
        c = ws.cell(i, jsheet)
        c.hyperlink = c.value
        c.font = Font(color="0563C1", underline="single")
    letters = {c: ws.cell(1, cols.index(c) + 1).column_letter for c in ["manual_two_wheel", "manual_four_plus", "parked_no_box", "missed"]}
    dv = DataValidation(type="whole", operator="between", formula1=0, formula2=500, allow_blank=True)
    ws.add_data_validation(dv)
    for L in letters.values():
        dv.add(f"{L}2:{L}{len(lab) + 1}")
    ws.freeze_panes = "B2"
    ws2 = wb.create_sheet("README")
    for line in README.splitlines():
        ws2.append([line])
    ws2.column_dimensions["A"].width = 110
    wb.save(path)


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    roi, images, det = load()
    pool = stratify(images)
    print("pool:", pool.stratum.value_counts().to_dict())
    s = sample(pool, rng)
    s = s.assign(stratum=pd.Categorical(s.stratum, STRATA, ordered=True)).sort_values(["stratum", "camera_id", "slot"])
    s["sample_id"] = [f"V{i:03d}" for i in range(1, len(s) + 1)]
    # แบ่ง 4 batch ให้คละกลุ่ม (ให้เพื่อนแบ่งกันนับ)
    s["batch"] = (np.arange(len(s)) % 4) + 1

    rows = []
    for r in s.itertuples():
        d = det[det.path == r.path]
        cnt = d[(d.conf >= CONF) & ~d.static]
        out_name = f"{r.sample_id}.jpg"
        draw_sheet(r, roi, d, OUT / "sheets" / out_name)
        rows.append(dict(
            sample_id=r.sample_id, batch=r.batch, stratum=r.stratum, split=r.split, camera_id=r.camera_id,
            slot=r.slot.strftime("%Y-%m-%d %H:%M"), light=r.light, bma_rain_level=r.bma_rain_level,
            sheet=f"sheets/{out_name}", path=r.path,
            yolo_two_wheel=int((cnt.vehicle_group == "two_wheel").sum()),
            yolo_four_plus=int((cnt.vehicle_group == "four_plus").sum()),
            yolo_static=int((d.static & (d.conf >= CONF)).sum()),
            yolo_low_conf=int((d.conf < CONF).sum()),
            **{c: np.nan for c in MANUAL_COLS}))
    lab = pd.DataFrame(rows)
    lab.to_csv(OUT / "validation_labels.csv", index=False, encoding="utf-8-sig")
    write_xlsx(lab, OUT / "validation_labels.xlsx")
    (OUT / "README_count.txt").write_text(README, encoding="utf-8")

    lines = [f"seed {SEED} · {len(lab)} ภาพ · {lab.camera_id.nunique()} กล้อง · conf {CONF}",
             f"pool ต่อกลุ่ม: {pool.stratum.value_counts().to_dict()}", "",
             "ภาพต่อกลุ่ม × split:", pd.crosstab(lab.stratum, lab.split, margins=True).to_string(), "",
             "กล้องต่อ split: " + str(lab.groupby("split").camera_id.nunique().to_dict()),
             "กล้องที่อยู่ทั้ง 2 split: " + str(len(set(lab[lab.split == 'tune'].camera_id) & set(lab[lab.split == 'test'].camera_id))),
             "ภาพสูงสุดต่อกล้อง: " + str(lab.camera_id.value_counts().max()), "",
             "ภาพต่อ batch: " + str(lab.batch.value_counts().sort_index().to_dict()), "",
             "YOLO เฉลี่ยต่อภาพ (2 ล้อ / 4 ล้อ+):",
             lab.groupby("stratum", observed=True)[["yolo_two_wheel", "yolo_four_plus"]].mean().round(1).to_string()]
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
