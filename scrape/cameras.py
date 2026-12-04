"""
1.2 พิกัดกล้อง: ตรวจไฟล์ location ของวิชา แล้วรวมกับ camera_audit.csv -> ตารางกล้องที่ทุก scraper ใช้

รัน (จากโฟลเดอร์ Project):
    python3 scrape/cameras.py
    ถ้าไฟล์พิกัดกล้องไม่ได้อยู่ใน cctv_images/ ให้ระบุเอง:  python3 scrape/cameras.py --raw path/to/file.csv

อ่าน:  ไฟล์พิกัด + step1/output/02_camera_audit/camera_audit.csv + step1/output/01_parse_qc/coverage_by_camera.csv
       + scrape/output/osm/osm_features.parquet (ถ้ามี จะเติมจำนวนเลนและชื่อถนนจาก osm.py)
ผลลัพธ์ (scrape/output/cameras/):
    cameras.csv         1 แถว = 1 กล้อง: พิกัดที่ตรวจแล้ว + pair_id, direction, lanes_per_dir จาก audit
    cameras_issues.csv  ปัญหาที่เจอ (id ซ้ำ, พิกัดหาย/สลับ/นอก กทม., id ไม่ตรงกับภาพ, คู่กล้องผิด)
    pair_check.csv      ระยะห่างของคู่กล้องใน audit + คู่ที่อยู่ใกล้กันแต่ไม่ได้จับคู่

ถ้าเดาชื่อคอลัมน์ในไฟล์พิกัดไม่ถูก ให้ระบุเอง: --id-col ... --lat-col ... --lon-col ...
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # โฟลเดอร์ Project
IMG_DIR = ROOT / "cctv_images"
AUDIT = ROOT / "step1" / "output" / "02_camera_audit" / "camera_audit.csv"
COVERAGE = ROOT / "step1" / "output" / "01_parse_qc" / "coverage_by_camera.csv"
OSM_DEFAULT = ROOT / "scrape" / "output" / "osm" / "osm_features.parquet"
OUT = ROOT / "scrape" / "output" / "cameras"

LAT_RANGE = (13.5, 14.0)            # กรอบ กทม. ตามแผน 1.2
LON_RANGE = (100.3, 100.95)
CENTER = (13.7567, 100.5018)        # อนุสาวรีย์ประชาธิปไตย (กม. 0): ขาเข้า = วิ่งเข้าหาจุดนี้
PAIR_NEAR_M = 150                   # ใกล้กันขนาดนี้ น่าจะเป็นจุดเดียวกันคนละทิศ
PAIR_FAR_M = 300                    # คู่ใน audit ที่ห่างกันเกินนี้ น่าจะจับคู่ผิด
ENC = "utf-8-sig"                   # เปิดใน Excel แล้วภาษาไทยไม่เพี้ยน


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """ทิศจากจุด 1 ไปจุด 2 (0 = เหนือ, 90 = ตะวันออก)"""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2) - np.radians(lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def find_col(df, exact, partial, given, what):
    if given:
        if given not in df.columns:
            raise SystemExit(f"ไม่มีคอลัมน์ '{given}' (มี: {list(df.columns)})")
        return given
    lower = {str(c).lower().strip(): c for c in df.columns}
    for cand in exact:
        if cand in lower:
            return lower[cand]
    for cand in partial:
        for low, orig in lower.items():
            if cand in low:
                return orig
    raise SystemExit(f"หาคอลัมน์ {what} ไม่เจอ (มี: {list(df.columns)}) ให้ใส่ --{what}-col เอง")


def norm_id(v) -> str:
    """'011', 'CAM11', 11.0 -> '11' ให้ตรงกับ camera_id ใน camera_audit.csv (เหมือน osm.py)"""
    m = re.search(r"\d+", str(v).split(".")[0])
    return str(int(m.group())) if m else str(v).strip()


def find_camera_csv() -> Path:
    """หาไฟล์พิกัดใน cctv_images/ แบบเดียวกับ osm.py (csv ที่มีคอลัมน์ lat/latitude)"""
    for p in sorted(IMG_DIR.glob("*.csv")) + sorted(IMG_DIR.glob("*/*.csv")):
        cols = pd.read_csv(p, nrows=0).columns.str.lower().str.strip()
        if "lat" in cols or "latitude" in cols:
            return p
    raise SystemExit("ไม่เจอไฟล์พิกัดกล้องใน cctv_images/ ให้ระบุด้วย --raw path/to/file.csv")


def load_locations(path: Path | None, args=None) -> pd.DataFrame:
    path = Path(path) if path else find_camera_csv()
    if not path.exists():
        raise SystemExit(f"ไม่เจอไฟล์พิกัด {path}")
    print(f"[locations] {path}")
    raw = pd.read_csv(path, encoding=ENC, dtype=str)
    opt = lambda k: getattr(args, k, None)  # noqa: E731
    id_col = find_col(raw, ["camera_id", "cam_id", "id", "camera", "code"], ["camera", "cam", "cctv", "id"], opt("id_col"), "id")
    lat_col = find_col(raw, ["lat", "latitude"], ["lat"], opt("lat_col"), "lat")
    lon_col = find_col(raw, ["lon", "lng", "long", "longitude"], ["lon", "lng"], opt("lon_col"), "lon")
    print(f"[columns] id={id_col!r}  lat={lat_col!r}  lon={lon_col!r}")
    return pd.DataFrame({
        "camera_id": raw[id_col].astype(str).str.strip().map(norm_id),
        "lat": pd.to_numeric(raw[lat_col], errors="coerce"),
        "lon": pd.to_numeric(raw[lon_col], errors="coerce"),
    })


def check_coords(loc: pd.DataFrame, log) -> pd.DataFrame:
    blank = loc["camera_id"].isin(["", "nan"])
    for i in loc.index[blank]:
        log("", "blank_id", f"แถว {i + 2}")
    loc = loc[blank == False]
    dup = loc["camera_id"].duplicated(keep="first")
    for cam in loc.loc[dup, "camera_id"]:
        log(cam, "duplicate_id", "เก็บแถวแรก")
    loc = loc[dup == False].reset_index(drop=True)

    loc["coord_flag"] = "ok"
    missing = loc["lat"].isna() | loc["lon"].isna()
    loc.loc[missing, "coord_flag"] = "missing"
    swapped = loc["lat"].between(*LON_RANGE) & loc["lon"].between(*LAT_RANGE)
    loc.loc[swapped, ["lat", "lon"]] = loc.loc[swapped, ["lon", "lat"]].to_numpy()
    loc.loc[swapped, "coord_flag"] = "swapped_fixed"
    inside = loc["lat"].between(*LAT_RANGE) & loc["lon"].between(*LON_RANGE)
    loc.loc[(inside == False) & (missing == False), "coord_flag"] = "outside_bkk"
    for _, r in loc[loc["coord_flag"] != "ok"].iterrows():
        log(r["camera_id"], f"coord_{r['coord_flag']}", f"lat={r['lat']}, lon={r['lon']}")

    loc["dist_center_km"] = (haversine_m(CENTER[0], CENTER[1], loc["lat"], loc["lon"]) / 1000).round(2)
    loc["bearing_from_center"] = bearing_deg(CENTER[0], CENTER[1], loc["lat"], loc["lon"]).round(0)
    return loc


def check_pairs(cams: pd.DataFrame, log) -> pd.DataFrame:
    """เทียบคู่ใน audit กับระยะห่างจริง และหาคู่ที่ใกล้กันแต่ไม่ได้จับคู่"""
    rows = []
    for pid, g in cams[cams["pair_id"] != ""].groupby("pair_id"):
        ids = g["camera_id"].tolist()
        dirs = sorted(g["direction"])
        dist = (haversine_m(g["lat"].iloc[0], g["lon"].iloc[0], g["lat"].iloc[-1], g["lon"].iloc[-1])
                if len(g) == 2 else np.nan)
        rows.append({"source": "audit", "pair_id": pid, "camera_a": ids[0], "camera_b": ids[-1],
                     "directions": "/".join(dirs), "distance_m": round(float(dist), 1) if pd.notna(dist) else np.nan})
        if len(g) != 2:
            log(",".join(ids), "pair_size", f"{pid} มี {len(g)} กล้อง (ควรเป็น 2)")
        elif dirs != ["in", "out"]:
            log(",".join(ids), "pair_direction", f"{pid} direction = {dirs} (ควรเป็น in คู่กับ out)")
        if pd.notna(dist) and dist > PAIR_FAR_M:
            log(",".join(ids), "pair_far", f"{pid} ห่างกัน {dist:.0f} ม. (เกิน {PAIR_FAR_M} ม.)")

    ok = cams.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    lat, lon = ok["lat"].to_numpy(), ok["lon"].to_numpy()
    d = haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    for i, j in zip(*np.where(np.triu(d <= PAIR_NEAR_M, k=1))):
        a, b = ok.loc[i], ok.loc[j]
        if a["pair_id"] != "" and a["pair_id"] == b["pair_id"]:
            continue
        rows.append({"source": "near_not_paired", "pair_id": "", "camera_a": a["camera_id"],
                     "camera_b": b["camera_id"], "directions": f"{a['direction']}/{b['direction']}",
                     "distance_m": round(float(d[i, j]), 1)})
    return pd.DataFrame(rows)


def run(raw: Path | None = None, audit: Path = AUDIT, osm: Path = OSM_DEFAULT, out: Path = OUT,
        args=None) -> pd.DataFrame:
    issues: list[dict] = []

    def log(cam, kind, detail):
        issues.append({"camera_id": cam, "issue": kind, "detail": detail})

    loc = check_coords(load_locations(raw, args), log)

    aud = pd.read_csv(audit, encoding=ENC, dtype=str).fillna("")
    aud["camera_id"] = aud["camera_id"].map(norm_id)
    aud = aud.rename(columns={"direction_in_out": "direction"})
    keep = ["camera_id", "location", "view_desc", "view_type", "direction", "pair_id", "lanes_per_dir",
            "usable", "issues", "review"]
    aud = aud[[c for c in keep if c in aud.columns]]

    for cam in sorted(set(aud["camera_id"]) - set(loc["camera_id"])):
        log(cam, "no_coords", "มีภาพ (อยู่ใน audit) แต่ไม่มีในไฟล์พิกัด")
    for cam in sorted(set(loc["camera_id"]) - set(aud["camera_id"])):
        log(cam, "no_images", "มีในไฟล์พิกัด แต่ไม่มีภาพ / ไม่อยู่ใน audit")
    if len(loc) != 100:
        log("", "camera_count", f"ไฟล์พิกัดมี {len(loc)} กล้อง (คาดว่า 100)")

    cams = aud.merge(loc, on="camera_id", how="outer")
    if COVERAGE.exists():
        cov = pd.read_csv(COVERAGE, encoding=ENC, dtype={"camera_id": str})
        cov["camera_id"] = cov["camera_id"].map(norm_id)
        cams = cams.merge(cov[["camera_id", "n_ok", "coverage_pct"]], on="camera_id", how="left")
    for col in ("direction", "pair_id"):
        cams[col] = cams[col].fillna("").str.strip()
    cams["direction"] = cams["direction"].str.lower()

    pairs = check_pairs(cams, log)

    # จำนวนเลน: นับจากภาพ (audit) ก่อน ถ้าไม่มีใช้ OSM (lanes_per_dir_osm จาก osm.py)
    lanes_img = pd.to_numeric(cams["lanes_per_dir"], errors="coerce")
    lanes_osm = pd.Series(np.nan, index=cams.index)
    cams["road_name"] = np.nan
    if osm is not None and Path(osm).exists():
        o = pd.read_parquet(osm)
        o["camera_id"] = o["camera_id"].astype(str).map(norm_id)
        o = o.set_index("camera_id")
        lane_col = next((c for c in ("lanes_per_dir_osm", "lanes_per_dir") if c in o), None)
        if lane_col:
            lanes_osm = pd.to_numeric(cams["camera_id"].map(o[lane_col]), errors="coerce")
        if "road_name" in o:
            cams["road_name"] = cams["camera_id"].map(o["road_name"])
        print(f"[osm] ใช้จำนวนเลน/ชื่อถนนจาก {osm}")
    cams["lanes_per_dir"] = lanes_img.fillna(lanes_osm)
    cams["lanes_from"] = np.select([lanes_img.notna(), lanes_osm.notna()], ["image", "osm"], default="missing")

    front = ["camera_id", "location", "view_desc", "lat", "lon", "coord_flag", "pair_id", "direction",
             "view_type", "lanes_per_dir", "lanes_from", "road_name", "usable"]
    cams = cams[front + [c for c in cams.columns if c not in front]]
    cams["_n"] = pd.to_numeric(cams["camera_id"], errors="coerce")
    cams = cams.sort_values(["_n", "camera_id"]).drop(columns="_n").reset_index(drop=True)

    out.mkdir(parents=True, exist_ok=True)
    cams.to_csv(out / "cameras.csv", index=False, encoding=ENC)
    pairs.to_csv(out / "pair_check.csv", index=False, encoding=ENC)
    iss = pd.DataFrame(issues, columns=["camera_id", "issue", "detail"])
    iss.to_csv(out / "cameras_issues.csv", index=False, encoding=ENC)

    print(f"\n=== ตรวจพิกัดกล้อง: {len(cams)} กล้อง ===")
    print(iss["issue"].value_counts().to_string() if len(iss) else "ไม่พบปัญหา")
    n_pairs = (pairs["source"] == "audit").sum() if len(pairs) else 0
    n_near = (pairs["source"] == "near_not_paired").sum() if len(pairs) else 0
    print(f"คู่ใน audit {n_pairs} คู่ | กล้องที่อยู่ใกล้กัน <= {PAIR_NEAR_M} ม. แต่ไม่ได้จับคู่ {n_near} คู่")
    print(f"[done] {out / 'cameras.csv'}  (รายละเอียดปัญหา: cameras_issues.csv, pair_check.csv)")
    return cams


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=None, help="csv พิกัดกล้อง (ค่าเริ่มต้น: หาใน cctv_images/)")
    ap.add_argument("--audit", type=Path, default=AUDIT)
    ap.add_argument("--osm", type=Path, default=OSM_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--id-col"); ap.add_argument("--lat-col"); ap.add_argument("--lon-col")
    args = ap.parse_args()
    run(args.raw, args.audit, args.osm, args.out, args)


if __name__ == "__main__":
    main()
