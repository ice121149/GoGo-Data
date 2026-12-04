"""
ขั้นที่ 1.5: OpenStreetMap (Overpass API) -> ข้อมูลรอบกล้อง
นับสถานที่ในรัศมี 500 ม. ของแต่ละกล้อง + หาถนนสายหลักที่ใกล้กล้องที่สุดและจำนวนเลนต่อทิศ

รัน (จากโฟลเดอร์ Project):  python3 OpenStreetMap/osm.py
    ถ้าไฟล์พิกัดกล้องไม่ได้อยู่ใน cctv_images/ ให้ระบุเอง:  python3 OpenStreetMap/osm.py --cameras path/to/cameras.csv
อ่านจาก step1/output/02_camera_audit/camera_audit.csv (รายชื่อกล้อง 100 ตัว + lanes_per_dir ที่นับจากภาพ)
ผลลัพธ์ (OpenStreetMap/output/):
    osm_features.parquet / .csv   1 แถว = 1 กล้อง (A1 ใช้จำนวนเลน, A3/A4 ใช้จำนวนสถานที่)
    raw/osm_pois.json, raw/osm_roads.json   ข้อมูลดิบจาก Overpass (รันซ้ำจะใช้ไฟล์นี้ ลบทิ้งถ้าต้องการดึงใหม่)
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]      # โฟลเดอร์ Project
IMG_DIR = ROOT / "cctv_images"
AUDIT_CSV = ROOT / "step1" / "output" / "02_camera_audit" / "camera_audit.csv"
OUT = ROOT / "OpenStreetMap" / "output"
RAW = OUT / "raw"

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
RADIUS_M = 500
EARTH_R = 6_371_000.0
ROAD_RE = "^(motorway|trunk|primary|secondary|tertiary)$"   # ไม่รวม *_link (ทางขึ้นลง)
CATS = ["school", "office", "mall", "retail", "transit", "hospital", "market"]
HEADERS = {  # Overpass ปฏิเสธ (406/429) ถ้าไม่มี User-Agent ที่บอกว่าเป็นใคร
    "User-Agent": "GoGo-Data-2110403/1.0 (Chulalongkorn student project; osm.py)",
    "Accept": "application/json",
}
FAR_ROAD_M = 50                                  # ถนนที่ใกล้สุดห่างเกินนี้ ควรเช็กด้วยตา


# ---------------------------------------------------------------- Overpass
def overpass(query: str, raw_path: Path) -> dict:
    if raw_path.exists():
        print(f"ใช้ไฟล์ดิบเดิม {raw_path.relative_to(ROOT)}")
        return json.loads(raw_path.read_text(encoding="utf-8"))
    for rnd in range(2):                          # วน endpoint ทั้งหมด 2 รอบ
        for url in ENDPOINTS:
            try:
                r = requests.post(url, data={"data": query}, headers=HEADERS, timeout=360)
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    data = r.json()
                    if "remark" in data and not data.get("elements"):   # timeout/memory ฝั่งเซิร์ฟเวอร์
                        print(f"{url} -> {data['remark'][:120]} ลองที่อื่น")
                        continue
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(r.text, encoding="utf-8")
                    print(f"บันทึก {raw_path.relative_to(ROOT)} ({len(r.content)/1e6:.1f} MB) จาก {url}")
                    return data
                if r.status_code == 400:
                    raise RuntimeError(f"query ผิด: {r.text[:500]}")
                print(f"{url} -> HTTP {r.status_code} ลองที่อื่น")
            except requests.RequestException as e:
                print(f"{url} -> {type(e).__name__} ลองที่อื่น")
            time.sleep(5)
        print("ทุกเซิร์ฟเวอร์ไม่ว่าง รอ 60 วินาทีแล้วลองใหม่")
        time.sleep(60)
    raise RuntimeError("Overpass ใช้ไม่ได้ทุก endpoint ลองรันใหม่ภายหลัง (ส่วนที่โหลดแล้วจะไม่โหลดซ้ำ)")


# ---------------------------------------------------------------- กล้อง
def norm_id(v) -> str:
    """'011', 'CAM11', 11.0 -> '11' ให้ตรงกับ camera_id ใน camera_audit.csv"""
    m = re.search(r"\d+", str(v).split(".")[0])
    return str(int(m.group())) if m else str(v).strip()


def find_camera_csv() -> Path:
    for p in sorted(IMG_DIR.glob("*.csv")) + sorted(IMG_DIR.glob("*/*.csv")):
        cols = pd.read_csv(p, nrows=0).columns.str.lower().str.strip()
        if "lat" in cols or "latitude" in cols:
            return p
    raise FileNotFoundError("ไม่เจอไฟล์พิกัดกล้องใน cctv_images/ ให้ระบุด้วย --cameras path/to/file.csv")


def load_cameras(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in df.columns}  # Camera_ID -> cameraid

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        raise KeyError(f"{path.name} ไม่มีคอลัมน์ {names} (มี: {list(df.columns)})")

    cams = pd.DataFrame({
        "camera_id": df[pick("cameraid", "camid", "camera", "id", "cctvid")].map(norm_id),
        "lat": pd.to_numeric(df[pick("lat", "latitude")], errors="coerce"),
        "lon": pd.to_numeric(df[pick("lon", "lng", "long", "longitude")], errors="coerce"),
    }).drop_duplicates("camera_id")
    swapped = cams["lat"] > 90                   # lat/lon สลับกัน
    if swapped.any():
        print(f"แก้ lat/lon สลับกัน {swapped.sum()} กล้อง")
        cams.loc[swapped, ["lat", "lon"]] = cams.loc[swapped, ["lon", "lat"]].values
    ok = cams["lat"].between(13.4, 14.1) & cams["lon"].between(100.2, 101.0)
    if (~ok).any():
        print("⚠️ พิกัดไม่อยู่ใน กทม. (ข้าม):", cams.loc[~ok, "camera_id"].tolist())
    return cams[ok].reset_index(drop=True)


def bbox(cams: pd.DataFrame, pad: float = 0.01) -> str:  # 0.01° ≈ 1.1 กม. > รัศมี 500 ม.
    return f"{cams.lat.min()-pad},{cams.lon.min()-pad},{cams.lat.max()+pad},{cams.lon.max()+pad}"


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------- สถานที่ (POI)
def poi_categories(t: dict) -> set:
    c = set()
    a = t.get("amenity")
    if a in ("school", "university", "college"):
        c.add("school")
    if a == "hospital":
        c.add("hospital")
    if a == "marketplace":
        c.add("market")
    if "office" in t or t.get("building") == "office":
        c.add("office")
    if t.get("shop") == "mall":
        c.add("mall")                             # ห้างจริง
    if t.get("building") == "retail":
        c.add("retail")                           # อาคารพาณิชย์/ตึกแถว (แยกจากห้าง เพราะเยอะมากในย่านเก่า)
    if t.get("railway") == "station":
        c.add("transit")
    return c


def fetch_pois(bb: str) -> pd.DataFrame:
    # nwr = node/way/relation เพราะสถานที่ใหญ่มักวาดเป็นพื้นที่, out center = ได้จุดกึ่งกลางของพื้นที่
    # แบ่งเป็นหลาย query เล็ก ๆ (query เดียวก้อนใหญ่มักโดน 502/504) แต่ละก้อนเก็บไฟล์ดิบแยกกัน
    bodies = {
        "amenity": f'nwr["amenity"~"^(school|university|college|hospital|marketplace)$"]({bb});',
        "office": f'nwr["office"]({bb});',
        "building": f'nwr["building"~"^(office|retail)$"]({bb});',
        "mall_station": f'(nwr["shop"="mall"]({bb}); nwr["railway"="station"]({bb}););',
    }
    elements = []
    if (RAW / "osm_pois.json").exists():          # ไฟล์ดิบจากเวอร์ชันเก่า (query ก้อนเดียว)
        elements = overpass("", RAW / "osm_pois.json").get("elements", [])
    else:
        for name, body in bodies.items():
            q = f"[out:json][timeout:180];\n{body}\nout tags center;"
            elements += overpass(q, RAW / f"osm_pois_{name}.json").get("elements", [])
    seen, rows = set(), []
    for el in elements:
        key = (el["type"], el["id"])
        if key in seen:                           # element เดียวกันโผล่หลาย query
            continue
        seen.add(key)
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        if lat is None or lon is None:
            continue
        t = el.get("tags", {})
        name = (t.get("name") or t.get("name:th") or t.get("name:en") or "").strip()
        for cat in poi_categories(t):
            rows.append((cat, name, lat, lon))
    pois = pd.DataFrame(rows, columns=["cat", "name", "lat", "lon"])
    print("POI:", pois.cat.value_counts().to_dict())
    return pois


def count_pois(cams: pd.DataFrame, pois: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"camera_id": cams.camera_id})
    for cat in CATS:
        p = pois[pois.cat == cat]
        counts = np.zeros(len(cams), dtype=int)
        if len(p):
            d = haversine(cams.lat.values[:, None], cams.lon.values[:, None],
                          p.lat.values[None, :], p.lon.values[None, :])
            within = d <= RADIUS_M
            names = p.name.values
            named = names != ""
            for i in range(len(cams)):
                m = within[i]
                # dedupe: ชื่อเดียวกันในรัศมีนับครั้งเดียว (ที่เดียวกันวาดเป็นทั้งจุดและพื้นที่)
                counts[i] = len(set(names[m & named])) + int((m & ~named).sum())
        out[f"n_{cat}"] = counts
    return out


# ---------------------------------------------------------------- ถนน
def to_int(v):
    try:
        return int(str(v).split(";")[0].strip())
    except (TypeError, ValueError):
        return None


def lanes_info(t: dict):
    lanes = to_int(t.get("lanes"))
    fwd = to_int(t.get("lanes:forward"))
    bwd = to_int(t.get("lanes:backward"))
    oneway = t.get("oneway") in ("yes", "1", "-1", "true") or t.get("highway") == "motorway"
    if oneway and lanes:
        per_dir, src = lanes, "osm_oneway"           # ถนนวาดแยกฝั่ง: lanes = ทิศเดียว
    elif fwd and bwd:
        per_dir, src = min(fwd, bwd), "osm_fwd_bwd"
    elif lanes and not oneway:
        per_dir, src = lanes // 2, "osm_total_div2"   # lanes ใน OSM = รวม 2 ทิศ
    else:
        per_dir, src = None, "missing"                # ใช้ค่าที่นับจากภาพแทน
    return oneway, lanes, fwd, bwd, per_dir, src


def fetch_roads(bb: str) -> list:
    q = f"""[out:json][timeout:300];
way["highway"~"{ROAD_RE}"]({bb});
out tags geom;"""
    ways = overpass(q, RAW / "osm_roads.json").get("elements", [])
    print(f"ถนน: {len(ways)} เส้น")
    return ways


def nearest_roads(cams: pd.DataFrame, ways: list) -> pd.DataFrame:
    """ระยะจากกล้องถึงทุกส่วนของถนน (แปลงเป็นเมตรแบบ local) แล้วเลือกเส้นที่ใกล้สุด"""
    lat0 = np.radians(cams.lat.mean())
    k = np.pi / 180 * EARTH_R

    def xy(lat, lon):
        return np.asarray(lon) * np.cos(lat0) * k, np.asarray(lat) * k

    ax, ay, bx, by, wi = [], [], [], [], []
    for i, w in enumerate(ways):
        g = [p for p in (w.get("geometry") or []) if p]
        if len(g) < 2:
            continue
        x, y = xy([p["lat"] for p in g], [p["lon"] for p in g])
        ax.append(x[:-1]); ay.append(y[:-1]); bx.append(x[1:]); by.append(y[1:])
        wi.append(np.full(len(g) - 1, i))
    ax, ay, bx, by, wi = map(np.concatenate, (ax, ay, bx, by, wi))
    dx, dy = bx - ax, by - ay
    l2 = np.maximum(dx * dx + dy * dy, 1e-9)

    rows = []
    px_all, py_all = xy(cams.lat.values, cams.lon.values)
    for cid, px, py in zip(cams.camera_id, px_all, py_all):
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / l2, 0, 1)
        d = np.hypot(ax + t * dx - px, ay + t * dy - py)
        j = int(d.argmin())
        w = ways[wi[j]]
        tags = w.get("tags", {})
        oneway, lanes, fwd, bwd, per_dir, src = lanes_info(tags)
        rows.append({
            "camera_id": cid,
            "road_name": tags.get("name") or tags.get("name:th") or "",
            "road_name_en": tags.get("name:en", ""),
            "highway": tags.get("highway"),
            "oneway": oneway,
            "lanes_total": lanes,
            "lanes_fwd": fwd,
            "lanes_bwd": bwd,
            "lanes_per_dir_osm": per_dir,
            "lanes_source": src,
            "road_dist_m": round(float(d[j]), 1),
            "osm_way_id": w["id"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", help="CSV พิกัดกล้อง (ค่าเริ่มต้น: หาใน cctv_images/)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cam_csv = Path(args.cameras) if args.cameras else find_camera_csv()
    print(f"พิกัดกล้อง: {cam_csv}")
    cams = load_cameras(cam_csv)

    audit = pd.read_csv(AUDIT_CSV, dtype={"camera_id": str})
    audit["camera_id"] = audit["camera_id"].map(norm_id)
    no_coord = sorted(set(audit.camera_id) - set(cams.camera_id), key=int)
    if no_coord:
        print(f"⚠️ กล้องใน camera_audit.csv ที่ไม่มีพิกัด ({len(no_coord)}):", no_coord)
    cams = cams[cams.camera_id.isin(audit.camera_id)].reset_index(drop=True)
    print(f"กล้องที่มีพิกัด: {len(cams)} / {len(audit)}")

    bb = bbox(cams)
    poi_counts = count_pois(cams, fetch_pois(bb))
    time.sleep(5)                                 # เว้นช่วงระหว่าง request
    roads = nearest_roads(cams, fetch_roads(bb))

    feats = (audit[["camera_id", "location", "lanes_per_dir"]]
             .rename(columns={"lanes_per_dir": "lanes_per_dir_audit"})
             .merge(cams, on="camera_id", how="left")
             .merge(poi_counts, on="camera_id", how="left")
             .merge(roads, on="camera_id", how="left"))
    int_cols = [f"n_{c}" for c in CATS] + ["lanes_total", "lanes_fwd", "lanes_bwd",
                                           "lanes_per_dir_osm", "osm_way_id"]
    for c in int_cols:
        feats[c] = feats[c].astype("Int64")
    feats["lanes_per_dir_audit"] = pd.to_numeric(feats["lanes_per_dir_audit"], errors="coerce").astype("Int64")
    cols = ["camera_id", "location", "lat", "lon"] + [f"n_{c}" for c in CATS] + \
           ["road_name", "road_name_en", "highway", "oneway", "lanes_total", "lanes_fwd", "lanes_bwd",
            "lanes_per_dir_osm", "lanes_source", "lanes_per_dir_audit", "road_dist_m", "osm_way_id"]
    feats = feats[cols]

    feats.to_parquet(OUT / "osm_features.parquet", index=False)
    feats.to_csv(OUT / "osm_features.csv", index=False, encoding="utf-8-sig")

    # ---- สรุปให้ทีม
    print("\n=== สรุป ===")
    print(feats[[f"n_{c}" for c in CATS]].describe().loc[["mean", "max"]].round(1))
    print("\nlanes_source:", feats.lanes_source.value_counts(dropna=False).to_dict())
    miss = feats[feats.lanes_source == "missing"].camera_id.tolist()
    far = feats[feats.road_dist_m > FAR_ROAD_M].camera_id.tolist()
    both = feats.lanes_per_dir_osm.notna() & feats.lanes_per_dir_audit.notna()
    diff = feats[both & (feats.lanes_per_dir_osm != feats.lanes_per_dir_audit)].camera_id.tolist()
    print(f"OSM ไม่มีจำนวนเลน ใช้ค่าจากภาพแทน ({len(miss)}):", miss)
    print(f"ถนนที่ใกล้สุดห่าง > {FAR_ROAD_M} ม. อาจเป็นถนนตัดผ่าน ควรเช็กด้วยตา ({len(far)}):", far)
    print(f"จำนวนเลน OSM ไม่ตรงกับที่นับจากภาพ ({len(diff)}):", diff)
    print(f"\nบันทึก {(OUT / 'osm_features.parquet').relative_to(ROOT)} + .csv ({len(feats)} แถว)")


if __name__ == "__main__":
    main()
