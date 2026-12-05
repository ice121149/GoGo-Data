"""
06_count_density.py — นับรถใน ROI → ตาราง density ราย 10 นาที (HANDOFF.md ข้อ 6.1)

input  (ใน step1/output/):
  01_parse_qc/images.parquet, 04_detect/detections.parquet, 04_detect/processed.parquet,
  05_roi/roi.json, 02_camera_audit/camera_audit.csv
output (step1/output/06_density/):
  traffic_10min.parquet / .csv  — 1 แถว = camera_id × region × slot
  summary.txt

ขั้นตอน
  1. detections: vehicle_group ∈ {two_wheel, four_plus}, conf ≥ CONF
  2. จุดล้อ (bx, by) อยู่ใน ROI ไหน (ปรับสเกลถ้าขนาดภาพไม่ตรง roi.json) — ไม่อยู่ในกรอบไหน = ทิ้ง
  3. static filter: กรอบ IoU > 0.8 กับกรอบในภาพก่อนหน้า (ห่าง ≤ 20 นาที) = คันเดิม
     สายคันเดิมยาว ≥ 7 ช่อง (เกิน 1 ชม.) = รถจอด → ตัดทั้งสาย
  4. รวมต่อ camera × region × slot: n_two_wheel, n_four_plus, pcu
  5. ตารางช่องเวลาครบ 06:00–20:50 × 7 วัน; ภาพ ok ไม่มีรถ = 0, ไม่มีภาพ ok = NaN
  6. density = pcu / P95 (camera+region); density_smooth = rolling median (3 ช่อง, junction 6)
  7. direction / pair_id จาก camera_audit

ค่าที่ตัดสินแล้ว (5 ธ.ค.): กล้อง 233 toward = in / away = out (อนุมานจาก OSM: กล้องหันเหนือบน ถ.พระราม 5) · PCU train = 1.0 · กล้อง 301 (ไม่มี ROI) ตัดออก
เกณฑ์ IoU 0.8 / สาย ≥ 7 ช่อง / PCU / window = ความเห็น ยังไม่ validate

ใช้:  .venv/bin/python step1/06_count_density.py [--conf 0.25]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEF_IN = HERE / "output"
DEF_OUT = HERE / "output" / "06_density"

TZ = "Asia/Bangkok"
CONF = 0.25
IOU_SAME = 0.8          # IoU เกินนี้ = คันเดิม
STATIC_MIN_RUN = 7      # สายคันเดิม ≥ 7 ช่อง (> 1 ชม.) = รถจอด
MAX_GAP = pd.Timedelta(minutes=20)
PCU = {"bicycle": 0.5, "motorcycle": 0.5, "car": 1.0, "bus": 2.5, "truck": 2.5, "train": 1.0}
DAY_START, DAY_END = "06:00", "20:50"
SMOOTH_WIN = {"junction": 6}  # อื่นๆ = 3
REGION_DIR = {"233": {"toward": "in", "away": "out"}}  # ตรวจจาก OSM 5 ธ.ค. (คลองซ้าย/คูวังขวา, แยกข้างหน้า = หันเหนือ)


# ---------- 2. ROI ----------
def in_poly(x, y, poly):
    """ray casting แบบ vectorized"""
    P = np.asarray(poly, float)
    inside = np.zeros(len(x), bool)
    for i in range(len(P)):
        x1, y1 = P[i]
        x2, y2 = P[(i + 1) % len(P)]
        cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1)
        inside ^= cross
    return inside


def assign_region(det, roi):
    det = det[det.camera_id.isin(roi.keys())].copy()
    region = np.full(len(det), None, dtype=object)
    pos = det.groupby("camera_id").indices
    for cam, ii in pos.items():
        R = roi[cam]
        g = det.iloc[ii]
        x = (g.bx * R["img_w"] / g.img_w).to_numpy()
        y = (g.by * R["img_h"] / g.img_h).to_numpy()
        r = np.full(len(ii), None, dtype=object)
        for reg in R["regions"]:          # กรอบแรกที่ตรงก่อน
            m = in_poly(x, y, reg["points"]) & (r == None)  # noqa: E711
            r[m] = reg["name"]
        region[ii] = r
    det["region"] = region
    return det


# ---------- 3. static filter ----------
def iou_matrix(a, b):
    """a: (n,4), b: (m,4) พิกัดสัดส่วน x1,y1,x2,y2"""
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def static_flag(det):
    """คืน bool array: True = รถจอด (อยู่ในสายคันเดิมยาว ≥ STATIC_MIN_RUN ช่อง)"""
    det = det.sort_values(["camera_id", "slot"]).copy()
    box = np.c_[det.x1 / det.img_w, det.y1 / det.img_h, det.x2 / det.img_w, det.y2 / det.img_h]
    chain = np.arange(len(det))  # chain id ของแต่ละกรอบ
    cams = det.camera_id.to_numpy()
    slots = det.slot.to_numpy()
    # ขอบเขตของแต่ละภาพ (camera, slot) — 1 ภาพต่อ camera×slot (ตรวจแล้ว)
    key_change = np.r_[True, (cams[1:] != cams[:-1]) | (slots[1:] != slots[:-1])]
    starts = np.flatnonzero(key_change)
    ends = np.r_[starts[1:], len(det)]
    prev = None
    for s, e in zip(starts, ends):
        if prev is not None and cams[s] == cams[prev[0]] and (slots[s] - slots[prev[0]]) <= MAX_GAP:
            ps, pe = prev
            iou = iou_matrix(box[s:e], box[ps:pe])
            best = iou.argmax(axis=1)
            ok = iou[np.arange(e - s), best] > IOU_SAME
            chain[s:e][ok] = chain[ps:pe][best[ok]]
        prev = (s, e)
    size = pd.Series(chain).map(pd.Series(chain).value_counts()).to_numpy()
    flag = pd.Series(size >= STATIC_MIN_RUN, index=det.index)
    return flag


# ---------- main ----------
def run(input_path=DEF_IN, output_path=DEF_OUT, conf=CONF):
    inp, out = Path(input_path), Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(msg):
        print(msg)
        log.append(msg)

    roi = json.loads((inp / "05_roi/roi.json").read_text())
    images = pd.read_parquet(inp / "01_parse_qc/images.parquet",
                             columns=["path", "camera_id", "slot", "quality_flag", "light", "day_type", "date", "hour"])
    processed = pd.read_parquet(inp / "04_detect/processed.parquet", columns=["path", "camera_id", "slot"])
    audit = pd.read_csv(inp / "02_camera_audit/camera_audit.csv", dtype={"camera_id": str})
    det = pd.read_parquet(inp / "04_detect/detections.parquet",
                          columns=["path", "camera_id", "slot", "cls_name", "vehicle_group", "conf",
                                   "x1", "y1", "x2", "y2", "bx", "by", "img_w", "img_h"])

    no_roi = sorted(set(images.camera_id) - set(roi))
    say(f"กล้องทั้งหมด {images.camera_id.nunique()} · มี ROI {len(roi)} · ตัดออก (ไม่มี ROI): {no_roi}")

    # 1
    det = det[det.vehicle_group.isin(["two_wheel", "four_plus"]) & (det.conf >= conf)]
    # 2
    det = assign_region(det, roi)
    n_veh = len(det)
    share = det.groupby("camera_id").region.apply(lambda s: s.notna().mean())
    det = det[det.region.notna()]
    say(f"กรอบรถ conf≥{conf}: {n_veh:,} · อยู่ใน ROI {len(det):,} ({len(det) / n_veh:.1%})")
    # 3
    det["static"] = static_flag(det)
    n_static = int(det.static.sum())
    say(f"static filter (IoU>{IOU_SAME}, สาย≥{STATIC_MIN_RUN} ช่อง): ตัด {n_static:,} กรอบ ({n_static / len(det):.1%})")
    static_by_cam = det.groupby("camera_id").static.mean().sort_values(ascending=False)

    # 4
    det["pcu"] = det.cls_name.map(PCU)
    assert det.pcu.notna().all(), det.loc[det.pcu.isna(), "cls_name"].unique()
    moving = det[~det.static]
    agg = (moving.assign(tw=moving.vehicle_group.eq("two_wheel"), fp=moving.vehicle_group.eq("four_plus"))
           .groupby(["camera_id", "region", "slot"])
           .agg(n_two_wheel=("tw", "sum"), n_four_plus=("fp", "sum"), pcu=("pcu", "sum")))
    st = det[det.static].groupby(["camera_id", "region", "slot"]).size().rename("n_static_removed")

    # 5 ตารางช่องเวลาครบ
    dates = sorted(images.slot.dt.normalize().unique())
    times = pd.date_range(f"2000-01-01 {DAY_START}", f"2000-01-01 {DAY_END}", freq="10min")
    slots = pd.DatetimeIndex([d + (t - t.normalize()) for d in dates for t in times])
    regions = [(cam, r["name"]) for cam, R in roi.items() for r in R["regions"]]
    grid = pd.DataFrame(
        [(c, r, s) for c, r in regions for s in slots], columns=["camera_id", "region", "slot"])
    have = processed[["camera_id", "slot"]].drop_duplicates().assign(has_image=True)
    grid = grid.merge(have, on=["camera_id", "slot"], how="left")
    grid["has_image"] = grid.has_image.fillna(False).astype(bool)
    grid = grid.merge(agg.reset_index(), on=["camera_id", "region", "slot"], how="left")
    grid = grid.merge(st.reset_index(), on=["camera_id", "region", "slot"], how="left")
    for c in ["n_two_wheel", "n_four_plus", "pcu", "n_static_removed"]:
        grid[c] = grid[c].fillna(0).where(grid.has_image)  # มีภาพ ok ไม่มีรถ = 0 / ไม่มีภาพ = NaN
    n_21 = int((processed.slot.dt.strftime("%H:%M") > DAY_END).sum())
    say(f"ช่วง {DAY_START}–{DAY_END} × {len(dates)} วัน = {len(slots)} ช่อง/region · "
        f"ตัดภาพช่อง 21:00 ออก {n_21} ภาพ (มีแค่ครึ่งเดียว)")

    # 6 density
    p95 = grid.groupby(["camera_id", "region"]).pcu.quantile(0.95).rename("pcu_p95")
    grid = grid.merge(p95.reset_index(), on=["camera_id", "region"], how="left")
    grid["density"] = grid.pcu / grid.pcu_p95.where(grid.pcu_p95 > 0)
    grid = grid.sort_values(["camera_id", "region", "slot"]).reset_index(drop=True)
    grid["date"] = grid.slot.dt.strftime("%Y-%m-%d")
    grid["density_smooth"] = np.nan
    for (cam, reg, d), g in grid.groupby(["camera_id", "region", "date"]):
        w = SMOOTH_WIN.get(reg, 3)
        grid.loc[g.index, "density_smooth"] = g.density.rolling(w, center=True, min_periods=w // 2 + 1).median()

    # 7 direction / pair / meta
    a = audit.set_index("camera_id")
    dir_audit = a.direction_in_out.where(a.direction_in_out.isin(["in", "out"]))
    grid["direction"] = np.where(grid.region.isin(["road", "junction"]), grid.camera_id.map(dir_audit), None)
    for cam, m in REGION_DIR.items():
        sel = grid.camera_id == cam
        grid.loc[sel, "direction"] = grid.loc[sel, "region"].map(m)
    grid["pair_id"] = grid.camera_id.map(a.pair_id)
    grid["view_type"] = grid.camera_id.map(a.view_type)

    meta = images[images.quality_flag == "ok"][["camera_id", "slot", "light"]]
    grid = grid.merge(meta, on=["camera_id", "slot"], how="left")
    light_mode = meta.groupby("slot").light.agg(lambda s: s.mode().iat[0])
    grid["light"] = grid.light.fillna(grid.slot.map(light_mode))
    grid["hour"] = grid.slot.dt.hour.astype("int32")
    grid["day_type"] = np.where(grid.slot.dt.day_of_week >= 5, "weekend", "weekday")
    grid["slot"] = grid.slot.dt.tz_localize(TZ)

    cols = ["camera_id", "region", "direction", "pair_id", "view_type", "slot", "date", "hour", "day_type", "light",
            "has_image", "n_two_wheel", "n_four_plus", "pcu", "n_static_removed", "pcu_p95", "density", "density_smooth"]
    grid = grid[cols]
    grid.to_parquet(out / "traffic_10min.parquet", index=False)
    grid.to_csv(out / "traffic_10min.csv", index=False)

    # ---------- สรุป ----------
    say(f"\nตาราง: {len(grid):,} แถว · {grid.camera_id.nunique()} กล้อง · {grid.groupby(['camera_id', 'region']).ngroups} กล้อง×region")
    say(f"region: {grid.drop_duplicates(['camera_id', 'region']).region.value_counts().to_dict()}")
    say(f"NaN (ไม่มีภาพ ok): {grid.pcu.isna().mean():.1%} · density NaN: {grid.density.isna().mean():.1%}")
    say(f"pcu ต่อช่อง: {grid.pcu.describe().round(2).to_dict()}")
    zero_p95 = p95[p95 == 0]
    if len(zero_p95):
        say(f"⚠️ P95 = 0 (density NaN ทั้งหมด): {list(zero_p95.index)}")
    low = share[share < 0.4].sort_values()
    say("\nกล้องที่รถอยู่ใน ROI < 40% (ROI source):")
    for cam, v in low.items():
        say(f"  {cam}: {v:.0%} ({roi[cam].get('source')})")
    say("\nกล้องที่ static filter ตัดมากสุด (สัดส่วนกรอบใน ROI):")
    for cam, v in static_by_cam.head(8).items():
        say(f"  {cam}: {v:.0%}")

    say("\nคู่ P1–P8 — ชั่วโมงที่ density เฉลี่ยสูงสุด (วันธรรมดา):")
    pr = grid[grid.pair_id.notna() & (grid.day_type == "weekday")]
    h = pr.groupby(["pair_id", "camera_id", "direction", "region", "hour"], dropna=False).density.mean().reset_index()
    for (pid, cam, d, reg), g in h.groupby(["pair_id", "camera_id", "direction", "region"], dropna=False):
        top = g.nlargest(2, "density")
        txt = ", ".join(f"{int(r.hour):02d}:00 ({r.density:.2f})" for r in top.itertuples())
        say(f"  {pid} {cam:>5} {str(d):>4} {reg:<7} {txt}")

    (out / "summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    return grid


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--input", default=str(DEF_IN))
    ap.add_argument("--output", default=str(DEF_OUT))
    args = ap.parse_args()
    run(args.input, args.output, args.conf)
