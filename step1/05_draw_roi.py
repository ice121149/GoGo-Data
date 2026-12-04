"""
ขั้นที่ 8: วาด ROI (กรอบพื้นที่ถนนที่จะนับรถ) ของแต่ละกล้อง

รัน (จากโฟลเดอร์ Project):
    python3 step1/05_draw_roi.py                  # เปิดหน้าต่างวาด: กล้องที่ยังไม่มี ROI หรือยังเป็นร่าง เรียงตามความสำคัญ
    python3 step1/05_draw_roi.py --cams 136 137   # วาด/แก้เฉพาะกล้องที่ระบุ
    python3 step1/05_draw_roi.py --all            # ไล่ดูทุกกล้อง
    python3 step1/05_draw_roi.py --preview        # วาด ROI ทับภาพ -> output/05_roi/preview/ (ไม่ต้องมีหน้าต่าง)

ลำดับความสำคัญ: กล้องคู่ P1–P8 -> กล้องที่เห็นสองฝั่ง -> ถนนฝั่งเดียว (usable=yes) -> ทางแยก -> ที่เหลือ (ข้าม usable=no)

กติกาการวาด (ดู view_type ใน camera_audit.csv):
    one_side      -> 1 กรอบชื่อ road
    both_sides    -> 2 กรอบชื่อ toward (รถวิ่งเข้าหากล้อง) และ away (รถวิ่งออกจากกล้อง)
    intersection  -> 1 กรอบชื่อ junction
    - ครอบเฉพาะผิวถนนในเลนที่รถวิ่ง ไม่รวมเลนจอดรถ ทางเท้า และแถบตัวหนังสือด้านล่าง
    - เอาเฉพาะช่วงที่รถยังตัวใหญ่พอ (ไม่ต้องลากไปถึงสุดปลายถนน)
    - กล้องคู่ (pair_id) ครอบเฉพาะเลนฝั่งใกล้กล้องที่เป็นทิศของกล้องนั้น ไม่เอาฝั่งตรงข้าม

ปุ่มในหน้าต่างวาด (ภาพขยาย 2 เท่า):
    คลิกซ้าย = เพิ่มจุด          u = ลบจุดล่าสุด
    1 / 2 / 3 / 4 = ตั้งชื่อกรอบที่กำลังวาดเป็น road / toward / away / junction
    Enter = ปิดกรอบ (อย่างน้อย 3 จุด)   c = ลบทุกกรอบของกล้องนี้   d = สลับภาพกลางวัน/กลางคืน
    n = บันทึกแล้วไปกล้องถัดไป   b = บันทึกแล้วย้อนกล้องก่อนหน้า   q = บันทึกแล้วออก

ผลลัพธ์ (step1/output/05_roi/):
    roi.json   {camera_id: {img_w, img_h, source, regions: [{name, points: [[x, y], ...]}]}}  พิกัดเป็น pixel ของภาพจริง
               source = claude_draft (ร่าง) / checked (มีคนกด n ยืนยันแล้ว)
    preview/   ภาพ ROI ทับภาพกลางวัน รายกล้อง และ preview_sheet_XX.jpg รวมแผ่นละ 12 กล้อง
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

from preprocess import load_image
from utils import IMG_DIR, OUT_02, OUT_05

SCALE = 2
ROI_PATH = OUT_05 / "roi.json"
KEY_NAMES = {ord("1"): "road", ord("2"): "toward", ord("3"): "away", ord("4"): "junction"}
DEFAULT_NAME = {"one_side": "road", "both_sides": "toward", "intersection": "junction"}
COLORS = {"road": (0, 200, 255), "toward": (0, 230, 0), "away": (255, 0, 255), "junction": (255, 180, 0)}


def load_roi():
    return json.loads(ROI_PATH.read_text(encoding="utf-8")) if ROI_PATH.exists() else {}


def save_roi(roi):
    OUT_05.mkdir(parents=True, exist_ok=True)
    ROI_PATH.write_text(json.dumps(roi, ensure_ascii=False, indent=1), encoding="utf-8")


def load_audit():
    return pd.read_csv(OUT_02 / "camera_audit.csv", dtype={"camera_id": str}, keep_default_na=False)


def priority(audit):
    def rank(r):
        if r.usable == "no":
            return 9
        if r.pair_id:
            return 0
        if r.view_type == "both_sides":
            return 1
        if r.view_type == "one_side" and r.usable == "yes":
            return 2
        if r.view_type == "intersection":
            return 3
        return 4
    a = audit.assign(rank=audit.apply(rank, axis=1))
    a = a[a["rank"] < 9].sort_values(["rank", "pair_id", "camera_id"], key=lambda s: s if s.name != "camera_id" else s.astype(int))
    return a


def render(img, regions, scale=SCALE, current=None, current_name=None, src_size=None):
    """วาดกรอบทับภาพ (ภาพขยาย scale เท่า) — ถ้าขนาดภาพต่างจากตอนวาด จะปรับพิกัดตามสัดส่วน"""
    h, w = img.shape[:2]
    sx = sy = 1.0
    if src_size:
        sx, sy = w / src_size[0], h / src_size[1]
    canvas = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
    overlay = canvas.copy()
    for reg in regions:
        pts = (np.array(reg["points"], dtype=float) * [sx * scale, sy * scale]).astype(np.int32)
        color = COLORS.get(reg["name"], (255, 255, 255))
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(canvas, [pts], True, color, 2)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(canvas, reg["name"], (int(cx) - 20, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(canvas, reg["name"], (int(cx) - 20, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)
    if current:
        color = COLORS.get(current_name, (255, 255, 255))
        pts = (np.array(current) * scale).astype(np.int32)
        for p in pts:
            cv2.circle(canvas, tuple(int(v) for v in p), 4, color, -1)
        if len(pts) > 1:
            cv2.polylines(canvas, [pts], False, color, 1)
    return canvas


def header(canvas, text):
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(canvas, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1, cv2.LINE_AA)
    return canvas


def edit_camera(row, roi, pos, total):
    """เปิดหน้าต่างวาดของกล้องหนึ่งตัว คืนปุ่มที่ใช้ออก ('n', 'b', 'q')"""
    cam = row.camera_id
    files = {"day": row.day_file, "night": row.night_file or row.day_file}
    which = "day"
    img = load_image(IMG_DIR / files[which])
    h, w = img.shape[:2]
    entry = roi.get(cam, {})
    regions = [dict(r) for r in entry.get("regions", [])]
    if entry and (entry.get("img_w"), entry.get("img_h")) != (w, h):     # ปรับพิกัดถ้าขนาดภาพต่าง
        sx, sy = w / entry["img_w"], h / entry["img_h"]
        regions = [{"name": r["name"], "points": [[round(x * sx), round(y * sy)] for x, y in r["points"]]} for r in regions]
    pts, state = [], {"name": DEFAULT_NAME.get(row.view_type, "road")}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append([int(round(x / SCALE)), int(round(y / SCALE))])

    win = "ROI"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    def finish(key):
        if len(pts) >= 3:
            regions.append({"name": state["name"], "points": [p[:] for p in pts]})
        if regions:
            roi[cam] = {"img_w": w, "img_h": h, "source": "checked", "regions": regions}
        else:
            roi.pop(cam, None)
        save_roi(roi)
        return key

    while True:
        canvas = render(img, regions, current=pts, current_name=state["name"])
        info = (f"[{pos}/{total}] CAM {cam} | {row.view_type} | dir={row.direction_in_out} pair={row.pair_id or '-'} | "
                f"drawing: {state['name']} | {which}")
        header(canvas, info)
        cv2.putText(canvas, "click=add  u=undo  1road 2toward 3away 4junction  Enter=close  c=clear  d=day/night  n=next b=back q=quit",
                    (6, canvas.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, canvas)
        k = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:        # กดปิดหน้าต่าง = ออก
            return finish("q")
        if k == 255:
            continue
        if k in KEY_NAMES:
            state["name"] = KEY_NAMES[k]
        elif k == ord("u") and pts:
            pts.pop()
        elif k in (10, 13):
            if len(pts) >= 3:
                regions.append({"name": state["name"], "points": [p[:] for p in pts]})
                pts.clear()
        elif k == ord("c"):
            regions.clear()
            pts.clear()
        elif k == ord("d"):
            which = "night" if which == "day" else "day"
            img = cv2.resize(load_image(IMG_DIR / files[which]), (w, h))
        elif k in (ord("n"), ord("b"), ord("q")):
            return finish(chr(k))


def preview(audit, roi):
    folder = OUT_05 / "preview"
    folder.mkdir(parents=True, exist_ok=True)
    tiles = []
    for cam in sorted(roi, key=lambda c: int(c) if c.isdigit() else 10**9):
        row = audit[audit.camera_id == cam]
        if row.empty:
            continue
        row = row.iloc[0]
        entry = roi[cam]
        img = load_image(IMG_DIR / row.day_file)
        canvas = render(img, entry["regions"], scale=2, src_size=(entry["img_w"], entry["img_h"]))
        header(canvas, f"CAM {cam} | {row.view_type} | dir={row.direction_in_out} pair={row.pair_id or '-'} | {entry.get('source', '')}")
        cv2.imwrite(str(folder / f"{cam}.jpg"), canvas)
        tiles.append(cv2.resize(canvas, (528, 432)))
    per = 12
    for i in range(0, len(tiles), per):
        group = tiles[i:i + per] + [np.zeros_like(tiles[0])] * (-len(tiles[i:i + per]) % 3)
        rows = [np.hstack(group[j:j + 3]) for j in range(0, len(group), 3)]
        cv2.imwrite(str(folder / f"preview_sheet_{i // per + 1:02d}.jpg"), np.vstack(rows))
    src = pd.Series({c: e.get("source", "") for c, e in roi.items()}).value_counts().to_dict()
    pr = priority(audit)
    missing = pr[~pr.camera_id.isin(roi.keys())]
    print(f"ROI ทั้งหมด {len(roi)} กล้อง {src} | ภาพอยู่ที่ {folder}")
    print(f"กล้องคู่ที่ยังไม่มี ROI: {missing[missing.pair_id != ''].camera_id.tolist()}")
    print(f"กล้องอื่นที่ยังไม่มี ROI: {len(missing[missing.pair_id == ''])} กล้อง")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="*", help="รหัสกล้องที่จะวาด/แก้")
    ap.add_argument("--all", action="store_true", help="ไล่ทุกกล้อง รวมที่ยืนยันแล้ว")
    ap.add_argument("--preview", action="store_true", help="แค่ทำภาพ preview ไม่เปิดหน้าต่าง")
    args = ap.parse_args()
    audit, roi = load_audit(), load_roi()
    if args.preview:
        preview(audit, roi)
        return

    todo = priority(audit)
    if args.cams:
        todo = audit.set_index("camera_id").loc[args.cams].reset_index()
    elif not args.all:
        todo = todo[todo.camera_id.map(lambda c: roi.get(c, {}).get("source") != "checked")]
    todo = todo.reset_index(drop=True)
    print(f"กล้องที่จะเปิด {len(todo)} กล้อง: {todo.camera_id.tolist()[:20]}{' ...' if len(todo) > 20 else ''}")

    i = 0
    while 0 <= i < len(todo):
        key = edit_camera(todo.iloc[i], roi, i + 1, len(todo))
        if key == "q":
            break
        i = max(0, i - 1) if key == "b" else i + 1
    cv2.destroyAllWindows()
    preview(audit, roi)


if __name__ == "__main__":
    main()
