"""
ขั้นที่ 5 (1.2 + 1.1 ขั้น 8): ROI polygon ของเลนขาเข้า / ขาออก / ถนน แล้วใช้แยกทิศรถใน detections

รัน (จากโฟลเดอร์ Project):
    python3 step1/roi.py draw --who sun      # วาด ROI ทีละกล้อง -> step1/output/05_roi/roi.json
    python3 step1/roi.py review              # วาด polygon ทับภาพ -> step1/output/05_roi/review/*.png ให้อีกคนตรวจ
    python3 step1/roi.py check --who ice     # ตรวจแล้ว ใส่ชื่อคนตรวจ (ใส่ --only 136 137 ถ้าตรวจบางกล้อง)

อ่าน: step1/output/02_camera_audit/camera_audit.csv (usable, direction_in_out, pair_id)
      step1/output/01_parse_qc/images.parquet (เลือกเฉพาะภาพ quality_flag = ok)

ใช้ใน script อื่น (ขั้น 8):
    import sys; sys.path.insert(0, "step1")
    from roi import assign_direction
    det = assign_direction(detections)   # เพิ่มคอลัมน์ direction: in / out / road / none / no_roi

ปุ่มตอนวาด
  คลิกซ้าย = เพิ่มจุด    คลิกขวา = ลบจุดล่าสุด
  i / o / r = วาด polygon ขาเข้า (เขียว) / ขาออก (แดง) / ถนนที่ไม่รู้ทิศ (เหลือง)
  c = ล้าง polygon ที่กำลังวาด     f / b = ภาพถัดไป / ก่อนหน้า (ถ้าภาพมืด หรือรถบังเส้นเลน)
  Enter หรือ s = บันทึกแล้วไปกล้องถัดไป    k = ข้าม    q / Esc = ออก (รันใหม่จะทำต่อจากที่ค้าง)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from utils import IMG_DIR, OUT_01, OUT_02, OUT_DIR

OUT_05 = OUT_DIR / "05_roi"
ROI_PATH = OUT_05 / "roi.json"
SIDES = ("in", "out", "road")
COLORS = {"in": (0, 200, 0), "out": (0, 0, 255), "road": (0, 210, 255)}   # BGR
MAX_W, MAX_H, MAX_ZOOM = 1300, 850, 4.0    # ภาพจริงเล็ก (352x288) จึงขยายให้คลิกง่าย
WIN = "ROI tool"
META = {
    "inbound_definition": "in = traffic moving toward Democracy Monument (km 0), 13.7567,100.5018",
    "point_rule": "vehicle point = bottom-center of bbox ((x1+x2)/2, y2) = bx, by in detections.parquet",
    "sides": "in / out = lanes of that direction, road = road area of a one-side camera whose direction is unknown",
    "coords": "pixels of the original image (see width/height)",
}


# ---------------------------------------------------------------- io
def imread_any(path: Path):
    """cv2.imread อ่านชื่อไฟล์ภาษาไทยบน Windows ไม่ได้ จึงอ่านเป็น bytes แล้ว decode"""
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite_any(path: Path, img) -> None:
    import cv2
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if ok:
        buf.tofile(str(path))


def load_roi(path: Path = ROI_PATH) -> dict:
    if path.exists():
        roi = json.loads(path.read_text(encoding="utf-8"))
        roi.setdefault("meta", META)
        roi.setdefault("cameras", {})
        return roi
    return {"meta": META, "cameras": {}}


def save_roi(roi: dict, path: Path = ROI_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(roi, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)   # เขียนไฟล์ชั่วคราวก่อน ถ้าโปรแกรมค้างกลางทาง roi.json เดิมไม่เสีย


# ---------------------------------------------------------------- เลือกภาพ / กล้อง
def image_index(images: Path = IMG_DIR) -> dict[str, list[Path]]:
    """camera_id -> รายการภาพ เรียงให้ภาพที่ดีสำหรับวาดมาก่อน
    (ขนาดภาพที่กล้องนั้นใช้บ่อยสุด, วันธรรมดา, ใกล้เที่ยง)"""
    pq = OUT_01 / "images.parquet"
    if pq.exists():
        df = pd.read_parquet(pq, columns=["path", "camera_id", "ts", "width", "height", "quality_flag"])
        df = df[df["quality_flag"] == "ok"].copy()
    else:   # ยังไม่ได้รัน 01: ไล่หาไฟล์เอง
        from utils import parse_filename
        rows = []
        for p in images.rglob("*.jpg"):
            info = parse_filename(p.name)
            if info:
                rows.append({"path": str(p.relative_to(images)), "camera_id": info["camera_id"],
                             "ts": info["ts"], "width": 0, "height": 0})
        df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"])
    df["size"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    common = df.groupby("camera_id")["size"].agg(lambda s: s.mode().iloc[0])
    df["odd_size"] = (df["size"] != df["camera_id"].map(common)).astype(int)
    df["weekend"] = (df["ts"].dt.weekday >= 5).astype(int)
    df["from_noon"] = (df["ts"].dt.hour * 60 + df["ts"].dt.minute - 12 * 60).abs()
    df = df.sort_values(["camera_id", "odd_size", "weekend", "from_noon"])
    return {cam: [images / p for p in g["path"]] for cam, g in df.groupby("camera_id")}


def cameras_to_draw(audit: Path, idx: dict, only: list[str] | None, include_no: bool) -> pd.DataFrame:
    cams = pd.read_csv(audit, encoding="utf-8-sig", dtype=str).fillna("")
    cams["direction"] = cams["direction_in_out"].str.strip().str.lower()
    if only:
        cams = cams[cams["camera_id"].isin(only)]
    elif include_no == False:
        cams = cams[cams["usable"].str.strip().str.lower().isin(["yes", "partial"])]
    cams = cams[cams["camera_id"].isin(list(idx))].copy()
    # กล้องคู่ (A1) มาก่อน ตามด้วยกล้องที่เห็น 2 ฝั่ง แล้วค่อยที่เหลือ
    cams["_order"] = np.select([cams["pair_id"] != "", cams["direction"] == "both"], [0, 1], default=2)
    cams["_num"] = pd.to_numeric(cams["camera_id"], errors="coerce")
    return cams.sort_values(["_order", "pair_id", "_num"]).drop(columns=["_order", "_num"])


def plan_for(direction: str) -> tuple[str, str]:
    """(polygon ที่ควรวาด, mode เริ่มต้น)"""
    return {"in": ("IN", "in"), "out": ("OUT", "out"), "both": ("IN + OUT", "in")}.get(
        direction, ("ROAD (or IN/OUT if you can tell)", "road"))


# ---------------------------------------------------------------- วาด
def draw_polys(img, polys: dict, active: str | None = None, scale: float = 1.0):
    import cv2
    over = img.copy()
    for side, pts in polys.items():
        if len(pts) >= 3:
            cv2.fillPoly(over, [(np.array(pts) * scale).astype(np.int32)], COLORS[side])
    vis = cv2.addWeighted(over, 0.25, img, 0.75, 0)
    for side, pts in polys.items():
        if not pts:
            continue
        arr = (np.array(pts) * scale).astype(np.int32)
        cv2.polylines(vis, [arr], len(pts) >= 3, COLORS[side], 3 if side == active else 2)
        for x, y in arr:
            cv2.circle(vis, (int(x), int(y)), 4, COLORS[side], -1)
        cx, cy = arr.mean(axis=0).astype(int)
        for color, th in (((255, 255, 255), 4), (COLORS[side], 2)):
            cv2.putText(vis, side.upper(), (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, th)
    return vis


def put_lines(img, lines: list[str]):
    import cv2
    y = 22
    for line in lines:
        if line:
            cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        y += 22
    return img


class Drawer:
    def __init__(self, img, polys: dict, mode: str):
        self.polys = {s: [list(p) for p in polys.get(s, [])] for s in SIDES}
        self.mode = mode
        self.w = self.h = None
        self.set_image(img)

    def set_image(self, img):
        h, w = img.shape[:2]
        if self.w and (w, h) != (self.w, self.h):       # ภาพคนละขนาด -> ย่อ/ขยายจุดตาม
            fx, fy = w / self.w, h / self.h
            self.polys = {s: [[round(x * fx), round(y * fy)] for x, y in p] for s, p in self.polys.items()}
        self.img, self.w, self.h = img, w, h
        self.scale = min(MAX_W / w, MAX_H / h, MAX_ZOOM)

    def on_mouse(self, event, x, y, flags, param):
        import cv2
        if event == cv2.EVENT_LBUTTONDOWN:
            px = min(max(int(round(x / self.scale)), 0), self.w - 1)
            py = min(max(int(round(y / self.scale)), 0), self.h - 1)
            self.polys[self.mode].append([px, py])
        elif event == cv2.EVENT_RBUTTONDOWN and self.polys[self.mode]:
            self.polys[self.mode].pop()

    def render(self, lines):
        import cv2
        big = cv2.resize(self.img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_CUBIC)
        return put_lines(draw_polys(big, self.polys, active=self.mode, scale=self.scale), lines)


def draw(args) -> None:
    import cv2
    idx = image_index(args.images)
    cams = cameras_to_draw(args.audit, idx, args.only, args.all)
    roi = load_roi(args.roi)
    todo = cams if args.redo else cams[cams["camera_id"].isin(list(roi["cameras"])) == False]
    print(f"ต้องวาด {len(todo)} / {len(cams)} กล้อง (ที่วาดแล้วอยู่ใน {args.roi})")
    if todo.empty:
        return

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    for n, (_, cam) in enumerate(todo.iterrows(), start=1):
        cam_id, direction, pair = cam["camera_id"], cam["direction"], cam["pair_id"]
        paths = idx[cam_id]
        k_img, first = 0, None
        while first is None and k_img < min(len(paths), 20):
            first = imread_any(paths[k_img]) if paths[k_img].exists() else None
            k_img += 0 if first is not None else 1
        if first is None:
            print(f"  อ่านภาพของกล้อง {cam_id} ไม่ได้ (เช็กว่า cctv_images อยู่ในโฟลเดอร์ Project)")
            continue
        old = roi["cameras"].get(cam_id, {})
        need, mode = plan_for(direction)
        drawer = Drawer(first, old, mode)
        cv2.setMouseCallback(WIN, drawer.on_mouse)
        msg = ""
        while True:
            lines = [f"[{n}/{len(todo)}] CAM {cam_id}  pair={pair or '-'}  dir={direction or '-'}  -> draw {need}",
                     f"mode {drawer.mode.upper()} (i/o/r)  L-click add, R-click undo, c clear",
                     f"img {k_img + 1}/{len(paths)} (f/b)  Enter save, k skip, q quit",
                     "stop the polygon ABOVE the text bar at the bottom", msg]
            cv2.imshow(WIN, drawer.render(lines))
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")
            if key == 255:
                continue
            if key in (ord("i"), ord("o"), ord("r")):
                drawer.mode = {ord("i"): "in", ord("o"): "out", ord("r"): "road"}[key]
            elif key == ord("c"):
                drawer.polys[drawer.mode] = []
            elif key in (ord("f"), ord("b")):
                k_img = (k_img + (1 if key == ord("f") else -1)) % len(paths)
                new = imread_any(paths[k_img]) if paths[k_img].exists() else None
                if new is not None:
                    drawer.set_image(new)
            elif key in (13, ord("s")):
                bad = [s for s, p in drawer.polys.items() if 0 < len(p) < 3]
                if bad or not any(drawer.polys.values()):
                    msg = "!! polygon needs >= 3 points" if bad else "!! nothing drawn"
                    continue
                roi["cameras"][cam_id] = {
                    "image": paths[k_img].name, "width": drawer.w, "height": drawer.h,
                    "direction": direction, "pair_id": pair,
                    **{s: drawer.polys[s] for s in SIDES},
                    "drawn_by": args.who, "drawn_at": datetime.now().isoformat(timespec="seconds"),
                    "checked_by": old.get("checked_by", ""),
                }
                save_roi(roi, args.roi)
                print(f"  saved {cam_id}: " + ", ".join(f"{s}={len(drawer.polys[s])}" for s in SIDES))
                break
            elif key == ord("k"):
                print(f"  skip {cam_id}")
                break
            elif key in (ord("q"), 27):
                save_roi(roi, args.roi)
                cv2.destroyAllWindows()
                print("ออกแล้ว ที่บันทึกไว้อยู่ใน", args.roi)
                return
    cv2.destroyAllWindows()
    print("ครบทุกกล้องแล้ว ->", args.roi)


def review(args) -> None:
    import cv2
    idx = image_index(args.images)
    roi = load_roi(args.roi)
    out = args.roi.parent / "review"
    out.mkdir(parents=True, exist_ok=True)
    for cam_id, e in roi["cameras"].items():
        paths = idx.get(cam_id, [])
        match = [p for p in paths if p.name == e.get("image")]
        src = match[0] if match else (paths[0] if paths else None)
        if src is None:
            print(f"  ไม่เจอภาพของกล้อง {cam_id}")
            continue
        img = imread_any(src)
        zoom = 2.0
        big = cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        vis = draw_polys(big, {s: e.get(s, []) for s in SIDES}, scale=zoom)
        put_lines(vis, [f"CAM {cam_id}  pair={e.get('pair_id') or '-'}  dir={e.get('direction') or '-'}",
                        f"drawn={e.get('drawn_by', '')}  checked={e.get('checked_by', '')}"])
        imwrite_any(out / f"{cam_id}.png", vis)
    print(f"เซฟ {len(roi['cameras'])} ภาพไว้ที่ {out} ให้อีกคนดูว่า IN/OUT ถูกฝั่ง แล้วรัน "
          f"python3 step1/roi.py check --who <ชื่อ>")


def mark_checked(args) -> None:
    roi = load_roi(args.roi)
    ids = [c for c in (args.only or list(roi["cameras"])) if c in roi["cameras"]]
    for cam_id in ids:
        roi["cameras"][cam_id]["checked_by"] = args.who
    save_roi(roi, args.roi)
    print(f"ใส่ checked_by={args.who} ให้ {len(ids)} กล้อง")


# ---------------------------------------------------------------- ใช้ในขั้น 8
def points_in_polygon(x: np.ndarray, y: np.ndarray, poly) -> np.ndarray:
    """ray casting แบบ vectorized: True ถ้าจุด (x, y) อยู่ใน polygon"""
    poly = np.asarray(poly, dtype=float)
    inside = np.zeros(len(x), dtype=bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        crosses = (yi > y) != (yj > y)
        x_cross = (xj - xi) * (y - yi) / ((yj - yi) if yj != yi else 1e-12) + xi
        inside ^= crosses & (x < x_cross)
        j = i
    return inside


def assign_direction(det: pd.DataFrame, roi: dict | Path = ROI_PATH) -> pd.DataFrame:
    """
    det: detections.parquet (ใช้ camera_id + bx, by ถ้ามี ไม่งั้นคำนวณจาก x1, x2, y2)
         ถ้ามี img_w, img_h และขนาดต่างจากภาพที่ใช้วาด ROI จะ scale จุดให้อัตโนมัติ
    คืน det + คอลัมน์ direction:
         in / out = อยู่ในเลนขาเข้า / ขาออก, road = บนถนนของกล้องที่ไม่รู้ทิศ,
         none = นอกถนน (รถจอด ทางเท้า ตัดทิ้งได้), no_roi = กล้องที่ยังไม่ได้วาด ROI
    """
    if isinstance(roi, (str, Path)):
        roi = load_roi(Path(roi))
    det = det.copy()
    if "bx" in det.columns and "by" in det.columns:
        px, py = det["bx"].to_numpy(dtype=float), det["by"].to_numpy(dtype=float)
    else:
        px = ((det["x1"] + det["x2"]) / 2).to_numpy(dtype=float)
        py = det["y2"].to_numpy(dtype=float)
    has_size = "img_w" in det.columns and "img_h" in det.columns
    direction = np.full(len(det), "no_roi", dtype=object)
    for cam_id, rows in det.groupby(det["camera_id"].astype(str)).indices.items():
        e = roi["cameras"].get(cam_id)
        if e is None:
            continue
        gx, gy = px[rows], py[rows]
        if has_size:
            gx = gx * e["width"] / det["img_w"].to_numpy(dtype=float)[rows]
            gy = gy * e["height"] / det["img_h"].to_numpy(dtype=float)[rows]
        res = np.full(len(rows), "none", dtype=object)
        for side in ("road", "out", "in"):      # polygon ทับกัน: in ชนะ out ชนะ road
            if len(e.get(side, [])) >= 3:
                res[points_in_polygon(gx, gy, e[side])] = side
        direction[rows] = res
    det["direction"] = direction
    return det


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["draw", "review", "check"])
    ap.add_argument("--images", type=Path, default=IMG_DIR)
    ap.add_argument("--audit", type=Path, default=OUT_02 / "camera_audit.csv")
    ap.add_argument("--roi", type=Path, default=ROI_PATH)
    ap.add_argument("--only", nargs="*", help="ทำเฉพาะ camera_id เหล่านี้ เช่น --only 136 137")
    ap.add_argument("--all", action="store_true", help="รวมกล้องที่ usable = no ด้วย")
    ap.add_argument("--redo", action="store_true", help="วาดใหม่ทับกล้องที่วาดแล้ว")
    ap.add_argument("--who", default="", help="ชื่อคนวาด / คนตรวจ")
    args = ap.parse_args()
    {"draw": draw, "review": review, "check": mark_checked}[args.cmd](args)


if __name__ == "__main__":
    main()
