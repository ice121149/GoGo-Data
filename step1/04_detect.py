"""
ขั้นที่ 7: รัน YOLO ตรวจจับรถในทุกภาพที่ quality_flag == "ok"

- ปรับภาพด้วย preprocess() ก่อนส่งเข้า YOLO (ภาพมืดจะถูกเพิ่มความสว่าง)
- เก็บ "กรอบดิบ" ทุกกรอบทุก class ที่ conf >= 0.1 ไว้ก่อน แล้วค่อยกรอง conf / ROI / class ทีหลังโดยไม่ต้องรันใหม่
- ค่าเริ่มต้น yolo11m + imgsz 640 (ทดสอบกับภาพจริงแล้ว: imgsz 1280 เจอรถน้อยกว่า 640 และช้ากว่า 4 เท่า)
- บันทึกผลเป็นชิ้น ๆ ทุก --chunk ภาพ ถ้าหยุดกลางทาง (ปิดเครื่อง กด Ctrl+C) รันคำสั่งเดิมซ้ำจะทำต่อจากที่ค้าง

รัน (จากโฟลเดอร์ Project):
    python3 step1/04_detect.py --benchmark 300          # 1) ทดสอบความเร็ว + ดูภาพตัวอย่าง (ไม่บันทึกผล)
    caffeinate -i python3 step1/04_detect.py            # 2) รันจริงทั้งหมด (caffeinate กัน Mac หลับ)
    python3 step1/04_detect.py --merge-only             # รวมชิ้นเป็นไฟล์เดียว (ปกติทำอัตโนมัติตอนรันจบ)

อ่านจาก step1/output/01_parse_qc/images.parquet  ->  ผลลัพธ์ (step1/output/04_detect/):
    detections.parquet    1 แถว = 1 กรอบที่ YOLO ตรวจเจอ
    processed.parquet     1 แถว = 1 ภาพที่รันแล้ว (รวมภาพที่ไม่เจอรถ ใช้แยก "ไม่เจอรถ" กับ "ยังไม่ได้รัน")
    preview/              ภาพที่วาดกรอบแล้ว ~100 ภาพ ไว้ตรวจด้วยตา
    run_info.json         setting ที่ใช้รัน
    parts/                ผลระหว่างทาง (ลบได้หลังได้ detections.parquet แล้ว)
"""
import argparse
import json
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from preprocess import load_image, preprocess
from utils import IMG_DIR, OUT_01, OUT_04

# จัดกลุ่ม COCO class เป็นยานพาหนะ (class อื่นเก็บไว้ด้วยแต่เป็น "other")
# YOLO มักทายรถ SUV/รถเมล์ที่มองจากมุมสูงเป็น "train" (เจอจริงในชุดนี้) จึงนับ train เป็นรถ 4 ล้อขึ้นไปด้วย
VEHICLE_GROUP = {1: "two_wheel", 3: "two_wheel", 2: "four_plus", 5: "four_plus", 6: "four_plus", 7: "four_plus"}
PARTS_DIR = OUT_04 / "parts"


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11m.pt", help="yolo11m.pt (แม่นกว่า) หรือ yolo11s.pt (เร็วกว่า ~2 เท่า)")
    ap.add_argument("--imgsz", type=int, default=640, help="ขนาดภาพที่ส่งเข้า YOLO (ภาพจริง 352x288)")
    ap.add_argument("--conf", type=float, default=0.10, help="เก็บกรอบที่ความมั่นใจ >= ค่านี้ (ตั้งต่ำไว้ก่อน)")
    ap.add_argument("--iou", type=float, default=0.70, help="NMS: สูง = เก็บกรอบที่ซ้อนกันได้มากขึ้น (รถติดชิดกัน)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=1000, help="บันทึกผลทุกกี่ภาพ")
    ap.add_argument("--device", default="auto", help="auto / mps / cpu / 0 (GPU)")
    ap.add_argument("--preview", type=int, default=100, help="จำนวนภาพตัวอย่างที่วาดกรอบเก็บไว้")
    ap.add_argument("--benchmark", type=int, default=0, help="ทดสอบความเร็วกับ N ภาพแล้วจบ (ไม่บันทึกผล)")
    ap.add_argument("--merge-only", action="store_true")
    return ap.parse_args()


def pick_device(arg):
    import torch
    if arg != "auto":
        return arg
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return 0
    return "cpu"


def load_images_ok():
    imgs = pd.read_parquet(OUT_01 / "images.parquet")
    return imgs.loc[imgs.quality_flag == "ok", ["path", "camera_id", "slot", "light"]].reset_index(drop=True)


def done_paths():
    done = set()
    for f in PARTS_DIR.glob("processed_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["path"]).path)
    return done


def detect_batch(model, rows, args, device):
    """รัน YOLO กับภาพชุดหนึ่ง คืน (รายการกรอบ, รายการภาพ, ภาพที่วาดกรอบแล้ว)"""
    arrays = [preprocess(load_image(IMG_DIR / p)) for p in rows.path]
    results = model.predict(arrays, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                            device=device, verbose=False)
    dets, proc, plots = [], [], []
    for r, img, res in zip(rows.itertuples(index=False), arrays, results):
        h, w = img.shape[:2]
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        is_veh = np.isin(cls, list(VEHICLE_GROUP))
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, cls):
            dets.append({
                "path": r.path, "camera_id": r.camera_id, "slot": r.slot,
                "cls_id": int(k), "cls_name": res.names[int(k)], "vehicle_group": VEHICLE_GROUP.get(int(k), "other"),
                "conf": float(c),
                "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                # จุดกึ่งกลางขอบล่าง = จุดที่ล้อแตะถนน ใช้เช็กว่าอยู่ใน ROI ไหน
                "bx": float((x1 + x2) / 2), "by": float(y2),
                "img_w": w, "img_h": h,
                "area_frac": float((x2 - x1) * (y2 - y1) / (w * h)),
            })
        proc.append({"path": r.path, "camera_id": r.camera_id, "slot": r.slot, "light": r.light,
                     "img_w": w, "img_h": h, "n_boxes": len(cls),
                     "n_veh_conf25": int(((confs >= 0.25) & is_veh).sum())})
        plots.append(res)
    return dets, proc, plots


def save_preview(res, r, folder):
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{r.camera_id}_{pd.Timestamp(r.slot):%m%d_%H%M}_{r.light}.jpg"   # ชื่อไฟล์ภาษาอังกฤษล้วน
    cv2.imwrite(str(folder / name), res.plot(line_width=1, font_size=8))


def benchmark(model, imgs, args, device):
    sample = imgs.sample(min(args.benchmark, len(imgs)), random_state=0).reset_index(drop=True)
    folder = OUT_04 / "benchmark_preview"
    detect_batch(model, sample.iloc[: min(4, len(sample))], args, device)        # warm-up ไม่จับเวลา
    t0, proc_all, n_saved = time.time(), [], 0
    for i in range(0, len(sample), args.batch):
        rows = sample.iloc[i:i + args.batch]
        _, proc, plots = detect_batch(model, rows, args, device)
        proc_all += proc
        for res, r in zip(plots, rows.itertuples(index=False)):
            if n_saved < args.preview:
                save_preview(res, r, folder)
                n_saved += 1
    dt = time.time() - t0
    speed = len(sample) / dt
    p = pd.DataFrame(proc_all)
    print(f"\n=== benchmark: {len(sample)} ภาพ | {speed:.1f} ภาพ/วินาที | device={device} imgsz={args.imgsz} model={args.model}")
    print(f"ถ้ารันทั้งหมด {len(imgs):,} ภาพ จะใช้ประมาณ {len(imgs) / speed / 60:.0f} นาที")
    print("จำนวนรถเฉลี่ยต่อภาพ (conf>=0.25) แยกตามแสง:")
    print(p.groupby("light")["n_veh_conf25"].mean().round(1).to_string())
    print(f"ภาพตัวอย่างที่วาดกรอบแล้ว: {folder}")


def merge():
    proc_files = sorted(PARTS_DIR.glob("processed_*.parquet"))
    if not proc_files:
        print("ยังไม่มีผลใน parts/")
        return
    # ใช้เฉพาะชิ้นที่บันทึกครบทั้ง detections และ processed
    det_files = [PARTS_DIR / f.name.replace("processed_", "detections_") for f in proc_files]
    proc = pd.concat([pd.read_parquet(f) for f in proc_files], ignore_index=True).drop_duplicates("path")
    dets = pd.concat([pd.read_parquet(f) for f in det_files if f.exists()], ignore_index=True)
    dets.to_parquet(OUT_04 / "detections.parquet", index=False)
    proc.to_parquet(OUT_04 / "processed.parquet", index=False)
    total = len(load_images_ok())
    print(f"\n=== merge: รันแล้ว {len(proc):,}/{total:,} ภาพ | กรอบทั้งหมด {len(dets):,} กรอบ")
    print("กรอบแยกตาม class (conf>=0.25, 10 อันดับแรก):")
    print(dets[dets.conf >= 0.25].cls_name.value_counts().head(10).to_string())
    print("จำนวนรถเฉลี่ยต่อภาพ (conf>=0.25) แยกตามแสง:")
    print(proc.groupby("light")["n_veh_conf25"].mean().round(1).to_string())


def main():
    args = get_args()
    OUT_04.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        merge()
        return

    from ultralytics import YOLO, __version__ as ul_version
    device = pick_device(args.device)
    model = YOLO(args.model)          # ครั้งแรกจะดาวน์โหลด weights อัตโนมัติ
    imgs = load_images_ok()

    if args.benchmark:
        benchmark(model, imgs, args, device)
        return

    done = done_paths()
    todo = imgs[~imgs.path.isin(done)].reset_index(drop=True)
    print(f"ภาพที่ต้องรัน {len(todo):,} ภาพ (รันไปแล้ว {len(done):,}) | device={device} imgsz={args.imgsz} model={args.model}")
    (OUT_04 / "run_info.json").write_text(json.dumps({
        "model": args.model, "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "device": str(device),
        "ultralytics": ul_version, "vehicle_group": VEHICLE_GROUP, "started": datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2))

    preview_every = max(1, len(imgs) // max(args.preview, 1))
    part_idx = len(list(PARTS_DIR.glob("processed_*.parquet")))
    t0 = time.time()
    for c0 in range(0, len(todo), args.chunk):
        chunk = todo.iloc[c0:c0 + args.chunk]
        dets_all, proc_all = [], []
        for i in range(0, len(chunk), args.batch):
            rows = chunk.iloc[i:i + args.batch]
            dets, proc, plots = detect_batch(model, rows, args, device)
            dets_all += dets
            proc_all += proc
            for res, r, idx in zip(plots, rows.itertuples(index=False), rows.index):
                if idx % preview_every == 0:
                    save_preview(res, r, OUT_04 / "preview")
        # บันทึก detections ก่อน แล้วค่อย processed (ถ้าหยุดระหว่างนี้ ชิ้นนี้จะถูกรันใหม่)
        pd.DataFrame(dets_all, columns=["path", "camera_id", "slot", "cls_id", "cls_name", "vehicle_group", "conf", "x1", "y1", "x2", "y2",
                                        "bx", "by", "img_w", "img_h", "area_frac"]
                     ).to_parquet(PARTS_DIR / f"detections_{part_idx:05d}.parquet", index=False)
        pd.DataFrame(proc_all).to_parquet(PARTS_DIR / f"processed_{part_idx:05d}.parquet", index=False)
        part_idx += 1
        n_done = c0 + len(chunk)
        speed = n_done / (time.time() - t0)
        eta = (len(todo) - n_done) / speed / 60
        print(f"[{n_done:,}/{len(todo):,}] {speed:.1f} ภาพ/วินาที | เหลืออีกประมาณ {eta:.0f} นาที", flush=True)

    merge()


if __name__ == "__main__":
    main()
