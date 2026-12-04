"""
ขั้นที่ 2: Parse ชื่อไฟล์ + ตรวจคุณภาพภาพ (ไฟล์เสีย / ภาพว่าง / ภาพมืด / ภาพค้าง / ซ้ำช่อง)

รัน (จากโฟลเดอร์ Project):
    python3 step1/01_parse_qc.py               # อ่านทุกภาพ คำนวณค่า แล้วติด flag
    python3 step1/01_parse_qc.py --flags-only  # ปรับเกณฑ์ด้านล่างแล้วติด flag ใหม่ ไม่ต้องอ่านภาพซ้ำ

ผลลัพธ์ (step1/output/01_parse_qc/):
    images_raw.parquet       ค่าที่คำนวณจากทุกภาพ (ยังไม่ติด flag)
    images.parquet           ทุกภาพ + quality_flag + slot + light + day_type
    coverage_by_camera.csv   จำนวนภาพใช้ได้ต่อกล้อง และจำนวนแต่ละ flag
"""
import argparse
import hashlib
import io
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from utils import IMG_DIR, OUT_01, SLOTS_PER_DAY, light_period, parse_filename, to_slot

# ---------- เกณฑ์ (ปรับได้หลังดู distribution) ----------
OVERLAY_FRAC = 0.12  # ไม่เอาแถบตัวหนังสือด้านล่างภาพมาคิดค่า
BLANK_STD = 8.0      # std ต่ำกว่านี้ = ภาพเกือบสีเดียว (No signal / จอเทา)
DARK_MEAN = 25.0     # ความสว่างเฉลี่ยต่ำกว่านี้ = มืดจนใช้ไม่ได้
FROZEN_MAD = 1.0     # ต่างจากภาพก่อนหน้าเฉลี่ยต่อ pixel น้อยกว่านี้ = ภาพค้าง
# ภาพ glitch (ถอดรหัสเพี้ยน เป็นบล็อกเทา หรือเขียวทั้งภาพ) — ต้องเข้า 2 เงื่อนไขพร้อมกัน
# ระวัง: ภาพตอนฝนตกหนักก็ไฟล์เล็กเหมือนกัน (หมอกฝนทำให้บีบอัดได้มาก) ห้ามตัดด้วยขนาดไฟล์อย่างเดียว
GLITCH_SIZE_RATIO = 0.6   # ขนาดไฟล์ < 60% ของค่ามัธยฐานของกล้องนั้น (ช่วงแสงเดียวกัน)
GLITCH_GRAY128 = 0.15     # และสัดส่วนบล็อก 8x8 ที่เป็นสีเทากลาง (128) แบนสนิท > 15%
GLITCH_SAT = 150          # หรือความอิ่มสีเฉลี่ย > 150 (ภาพเขียวทั้งภาพ)

FLAGS = ["bad_name", "corrupt", "placeholder", "blank", "glitch", "dark", "frozen", "dup_slot"]


def analyze_camera(cam_dir: str):
    """อ่านภาพทุกภาพของกล้องหนึ่งตัวตามลำดับเวลา แล้วคำนวณค่าที่ใช้ติด flag"""
    cam_dir = Path(cam_dir)
    rows, prev_small = [], None
    for p in sorted(cam_dir.glob("*.jpg")):
        row = {"path": str(p.relative_to(IMG_DIR)), "bytes": p.stat().st_size}
        info = parse_filename(p.name)
        row["parse_ok"] = info is not None
        row.update(info if info else {"camera_id": cam_dir.name})
        try:
            data = p.read_bytes()
            row["md5"] = hashlib.md5(data).hexdigest()
            im = Image.open(io.BytesIO(data))
            im.load()
            row["width"], row["height"] = im.size
            g = np.asarray(im.convert("L"))
            g = g[: int(g.shape[0] * (1 - OVERLAY_FRAC))]
            row["mean"], row["std"] = float(g.mean()), float(g.std())
            gi = Image.fromarray(g)
            small = np.asarray(gi.resize((88, 62)), dtype=np.float32)
            row["mad_prev"] = float(np.abs(small - prev_small).mean()) if prev_small is not None else np.nan
            prev_small = small
            row["phash"] = str(imagehash.phash(gi))
            rgb = np.asarray(im.convert("RGB"))
            row["sat"] = float(np.asarray(Image.fromarray(rgb).convert("HSV"))[..., 1].mean())
            full = np.asarray(im.convert("L"), dtype=np.float32)
            h8, w8 = (full.shape[0] // 8) * 8, (full.shape[1] // 8) * 8
            blocks = full[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
            row["gray128"] = float(((blocks.std(1) < 1.0) & (np.abs(blocks.mean(1) - 128) < 6)).mean())
            row["corrupt"] = False
        except Exception as e:  # เปิดไม่ได้ / ไฟล์ขาด
            row["corrupt"], row["error"] = True, str(e)[:120]
        rows.append(row)
    return rows


def apply_flags(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.sort_values(["camera_id", "ts"]).reset_index(drop=True)
    df["light"] = df["ts"].map(lambda t: light_period(t) if pd.notna(t) else None)
    df["size_ratio"] = df["bytes"] / df.groupby(["camera_id", "light"])["bytes"].transform("median")
    glitch = (df["size_ratio"] < GLITCH_SIZE_RATIO) & ((df["gray128"] > GLITCH_GRAY128) | (df["sat"] > GLITCH_SAT))
    # ภาพหน้าตาเหมือนกัน (phash ตรงกัน) โผล่หลายกล้อง = ภาพ placeholder ของระบบ เช่น แถบสีทดสอบ "No signal"
    cams_per_hash = df.groupby("phash")["camera_id"].nunique()
    placeholder = df["phash"].isin(cams_per_hash[cams_per_hash > 1].index)
    # ภาพเดิมเป๊ะซ้ำในกล้องเดียวกัน = ภาพค้างจาก server
    exact_dup = df.duplicated(["camera_id", "md5"], keep="first") & df["md5"].notna()
    conds = [
        ~df["parse_ok"].astype(bool),
        df["corrupt"].astype(bool),
        placeholder,
        df["std"] < BLANK_STD,
        glitch,
        df["mean"] < DARK_MEAN,
        exact_dup | (df["mad_prev"] < FROZEN_MAD),
    ]
    df["quality_flag"] = np.select(conds, FLAGS[:7], default="ok")

    df["slot"] = pd.to_datetime(df["ts"].map(lambda t: to_slot(t) if pd.notna(t) else pd.NaT))
    ok = df["quality_flag"] == "ok"
    dup = df[ok].duplicated(["camera_id", "slot"], keep="first")
    df.loc[dup[dup].index, "quality_flag"] = "dup_slot"  # ช่องเดียวมี 2 ภาพ เก็บภาพแรก

    df["date"] = df["slot"].dt.strftime("%Y-%m-%d")
    df["hour"] = df["slot"].dt.hour
    df["day_type"] = np.where(df["slot"].dt.dayofweek >= 5, "weekend", "weekday")
    return df


def save_flag_examples(df: pd.DataFrame, per_flag: int = 3):
    """ทำภาพตัวอย่างของแต่ละ flag -> qc_examples.jpg (แถวละ 1 flag)"""
    tiles = []
    for flag in ["placeholder", "blank", "glitch", "frozen", "dark"]:
        sub = df[df["quality_flag"] == flag]
        if sub.empty:
            continue
        sub = sub.iloc[np.linspace(0, len(sub) - 1, min(per_flag, len(sub))).astype(int)]
        row = []
        for _, r in sub.iterrows():
            im = Image.open(IMG_DIR / r["path"]).convert("RGB").resize((352, 288))
            canvas = Image.new("RGB", (352, 310), "black")
            canvas.paste(im, (0, 22))
            from PIL import ImageDraw
            ImageDraw.Draw(canvas).text((6, 4), f"{flag} | cam {r['camera_id']} | {r['ts']:%d-%m %H:%M}", fill=(255, 220, 0))
            row.append(np.asarray(canvas))
        while len(row) < per_flag:
            row.append(np.zeros_like(row[0]))
        tiles.append(np.hstack(row))
    if tiles:
        Image.fromarray(np.vstack(tiles)).save(OUT_01 / "qc_examples.jpg", quality=85)


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    n_days = df["date"].dropna().nunique()
    counts = pd.crosstab(df["camera_id"], df["quality_flag"]).reindex(columns=["ok"] + FLAGS, fill_value=0)
    counts.columns = [f"n_{c}" for c in counts.columns]
    info = df.groupby("camera_id").agg(location=("location", "first"), view_desc=("view_desc", "first"),
                                       n_files=("path", "size"))
    cov = info.join(counts)
    cov["coverage_pct"] = (100 * cov["n_ok"] / (SLOTS_PER_DAY * n_days)).round(1)
    return cov.reset_index().sort_values("coverage_pct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT_01.mkdir(parents=True, exist_ok=True)
    raw_path = OUT_01 / "images_raw.parquet"

    if args.flags_only:
        raw = pd.read_parquet(raw_path)
    else:
        cams = sorted(d for d in IMG_DIR.iterdir() if d.is_dir())
        rows, t0 = [], time.time()
        with ProcessPoolExecutor(args.workers) as ex:
            futs = {ex.submit(analyze_camera, str(d)): d.name for d in cams}
            for i, f in enumerate(as_completed(futs), 1):
                rows += f.result()
                print(f"[{i}/{len(cams)}] camera {futs[f]} done ({time.time() - t0:.0f}s)", flush=True)
        raw = pd.DataFrame(rows)
        raw.to_parquet(raw_path, index=False)

    df = apply_flags(raw)
    df.to_parquet(OUT_01 / "images.parquet", index=False)
    save_flag_examples(df)
    cov = coverage(df)
    cov.to_csv(OUT_01 / "coverage_by_camera.csv", index=False, encoding="utf-8-sig")

    print("\n=== quality_flag ===")
    print(df["quality_flag"].value_counts().to_string())
    print(f"\nกล้องทั้งหมด {len(cov)} ตัว | coverage ต่ำกว่า 80%: {(cov.coverage_pct < 80).sum()} ตัว")
    print(cov.head(10)[["camera_id", "n_files", "n_ok", "coverage_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
