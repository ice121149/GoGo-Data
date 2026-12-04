"""
ขั้นที่ 1: Camera audit
ทำ contact sheet ให้ดูทีละ 10 กล้อง (แต่ละกล้อง = ภาพกลางวัน | ภาพกลางคืน) และสร้าง camera_audit.csv ให้กรอกด้วยมือ
ต้องรัน 01_parse_qc.py ก่อน

รัน (จากโฟลเดอร์ Project):  python3 step1/02_camera_audit.py
อ่านจาก step1/output/01_parse_qc/  ->  ผลลัพธ์ (step1/output/02_camera_audit/):
    audit_sheets/sheet_01.jpg ... sheet_10.jpg
    camera_audit.csv   ข้อมูลอัตโนมัติ + คอลัมน์ว่างให้กรอก (ดูวิธีกรอกใน README.md)
"""
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from utils import IMG_DIR, OUT_01, OUT_02

REF_DATE = "2026-08-26"                    # วันพุธ (วันธรรมดา) ใช้เป็นวันอ้างอิง
TARGETS = {"DAY": "10:00", "NIGHT": "20:00"}
TILE_W, TILE_H, HEAD, GAP = 352, 288, 34, 10
PAIRS_PER_ROW, ROWS = 2, 5                 # 10 กล้องต่อแผ่น
MANUAL_COLS = ["view_type", "issues", "direction_in_out", "pair_id", "lanes_per_dir", "usable", "notes"]


def font(size):
    for name in ["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def pick(cam_df, hhmm):
    """เลือกภาพที่ quality = ok ที่ใกล้เวลาเป้าหมายที่สุด (ใช้วันอ้างอิงก่อน ถ้าไม่มีใช้วันอื่น)"""
    ok = cam_df[cam_df.quality_flag == "ok"]
    if ok.empty:
        return None
    same_day = ok[ok.date == REF_DATE]
    cand = same_day if not same_day.empty else ok
    h, m = map(int, hhmm.split(":"))
    tod = cand.ts.dt.hour * 60 + cand.ts.dt.minute
    return cand.loc[(tod - (h * 60 + m)).abs().idxmin()]


def tile(row, label, f):
    if row is None:
        im, txt = Image.new("RGB", (TILE_W, TILE_H), (70, 70, 70)), f"{label}: no OK image"
    else:
        im = Image.open(IMG_DIR / row.path).convert("RGB").resize((TILE_W, TILE_H))
        txt = f"{label}  {row.ts:%a %d-%m %H:%M}"
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, TILE_W, 24], fill=(0, 0, 0))
    d.text((6, 3), txt, fill=(255, 220, 0), font=f)
    return im


def main():
    df = pd.read_parquet(OUT_01 / "images.parquet")
    cov = pd.read_csv(OUT_01 / "coverage_by_camera.csv", dtype={"camera_id": str})
    cams = sorted(df.camera_id.unique(), key=lambda c: int(c) if c.isdigit() else 10**9)
    sheet_dir = OUT_02 / "audit_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    f_small, f_big = font(16), font(24)
    per_sheet, block_w, block_h = PAIRS_PER_ROW * ROWS, 2 * TILE_W, TILE_H + HEAD
    picks = []

    for s in range(0, len(cams), per_sheet):
        name = f"sheet_{s // per_sheet + 1:02d}.jpg"
        sheet = Image.new("RGB", (PAIRS_PER_ROW * (block_w + GAP) + GAP, ROWS * (block_h + GAP) + GAP), "white")
        draw = ImageDraw.Draw(sheet)
        for i, cam in enumerate(cams[s:s + per_sheet]):
            sel = {k: pick(df[df.camera_id == cam], v) for k, v in TARGETS.items()}
            x = GAP + (i % PAIRS_PER_ROW) * (block_w + GAP)
            y = GAP + (i // PAIRS_PER_ROW) * (block_h + GAP)
            draw.rectangle([x, y, x + block_w, y + HEAD], fill=(25, 40, 120))
            draw.text((x + 8, y + 4), f"CAM {cam}", fill="white", font=f_big)
            for j, (k, r) in enumerate(sel.items()):
                sheet.paste(tile(r, k, f_small), (x + j * TILE_W, y + HEAD))
            picks.append({"camera_id": cam, "sheet": name,
                          "day_file": "" if sel["DAY"] is None else sel["DAY"].path,
                          "night_file": "" if sel["NIGHT"] is None else sel["NIGHT"].path})
        sheet.save(sheet_dir / name, quality=85)
        print("saved", name, flush=True)

    audit = cov.merge(pd.DataFrame(picks), on="camera_id", how="right")
    for c in MANUAL_COLS:
        audit[c] = ""
    cols = ["camera_id", "location", "view_desc", "sheet", "n_files", "n_ok", "coverage_pct",
            "n_dark", "n_frozen", "n_blank", "n_placeholder", "n_glitch"] + MANUAL_COLS + ["day_file", "night_file"]
    audit[cols].to_csv(OUT_02 / "camera_audit.csv", index=False, encoding="utf-8-sig")
    print(f"camera_audit.csv: {len(audit)} กล้อง")


if __name__ == "__main__":
    main()
