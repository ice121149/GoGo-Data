"""
1.3 Open-Meteo: ฝนรายชั่วโมง + sunrise/sunset ตามพิกัดกล้อง (API)

รัน (จากโฟลเดอร์ Project):
    python3 web-scrape/Open-Meteo/open_meteo.py              # ยิง API แล้วเซฟ raw JSON ทันที
    python3 web-scrape/Open-Meteo/open_meteo.py --from-raw   # สร้างตารางใหม่จาก raw ที่เซฟไว้ (ไม่ยิง API)
    ถ้าไฟล์พิกัดกล้องไม่ได้อยู่ใน cctv_images/ ให้ระบุเอง:  python3 web-scrape/Open-Meteo/open_meteo.py --cameras path/to/file.csv

อ่าน: ไฟล์พิกัดกล้องของวิชา (csv ที่มีคอลัมน์ camera id, lat, lon) ใน cctv_images/ หาให้อัตโนมัติ
      ถ้าไม่เจอ ใช้ web-scrape/OpenStreetMap/output/osm_features.csv (มี lat, lon ครบ 100 กล้อง)
ผลลัพธ์ (web-scrape/Open-Meteo/output/):
    raw/*.json            response ดิบจาก API (เผื่อ API เปลี่ยนก่อนวันส่ง)
    weather_om.parquet    1 แถว = กล้อง x ชั่วโมง
        camera_id, grid_id, grid_lat, grid_lon, hour_end, date, precipitation, rain, showers,
        rain_mm, rain_level, rain_prev_1h, hours_since_rain, rain_phase, sunrise, sunset
    weather_om.csv        เหมือน parquet (เปิดดูใน Excel ได้)
    rain_summary.csv      ฝนตกวันไหน กี่ครั้ง กี่ชั่วโมง (ไว้บอกทีม)
    rain_events.csv       ช่วงฝนตก (เริ่ม-หยุด) ระดับเมือง ใช้กับ lag ใน A2

ใช้ตอนรวม fact_traffic (1.7):
    import sys; sys.path.insert(0, "web-scrape/Open-Meteo")
    from open_meteo import attach_weather
    fact = attach_weather(traffic_10min)   # ต้องมี camera_id, slot

ข้อควรระวัง
  * hour_end = เวลาท้ายชั่วโมง: แถว 15:00 คือฝนสะสม 14:00-15:00
    -> slot 14:10 (หรือ 14:20 ...) ต้องจับคู่กับ 15:00 (ปัดขึ้น) attach_weather() ทำให้แล้ว
  * ใช้ precipitation เป็น rain_mm ไม่ใช่ rain เพราะใน Open-Meteo 'rain' ไม่รวม 'showers'
    (ฝนฟ้าคะนองของ กทม. ส่วนใหญ่ไปอยู่ใน showers)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {
    # โมเดลพยากรณ์ความละเอียดสูง (ราว 1-11 กม.) ที่เก็บย้อนหลังไว้ -> ค่าเริ่มต้น
    "historical_forecast": ("https://historical-forecast-api.open-meteo.com/v1/forecast",
                            ["precipitation", "rain", "showers"]),
    # ERA5 reanalysis (กริดหยาบกว่า ราว 25 กม.) ไว้ใช้สำรอง
    "archive": ("https://archive-api.open-meteo.com/v1/archive", ["precipitation", "rain"]),
}
HERE = Path(__file__).resolve().parent              # โฟลเดอร์ Open-Meteo
# โฟลเดอร์ Project = โฟลเดอร์แม่ที่มี step1/ (หาเอง ย้าย Open-Meteo ไปไว้ที่ไหนก็ยังทำงาน)
ROOT = next((p for p in HERE.parents if (p / "step1").is_dir()), HERE.parents[1])
IMG_DIR = ROOT / "cctv_images"
OUT = HERE / "output"
OSM_FEATURES = HERE.parent / "OpenStreetMap" / "output" / "osm_features.csv"   # มี camera_id, lat, lon
TZ = "Asia/Bangkok"
BKK_OFFSET = 7 * 3600
STUDY_START, STUDY_END = "2026-08-25", "2026-08-31"
FETCH_START = "2026-08-24"   # ดึงเผื่อ 1 วัน ให้ rain_prev_1h / hours_since_rain ตอนเช้าวันแรกไม่เป็น NaN
RAIN_MM = 0.1                # >= 0.1 มม./ชม. = ฝนตก (ตรงกับ rain_level ในข้อ 2)
HEAVY_MM = 2.5
BATCH = 50
ENC = "utf-8-sig"


# ---------------------------------------------------------------- 1) จุดที่จะยิง request
def norm_id(v) -> str:
    """'011', 'CAM11', 11.0 -> '11' ให้ตรงกับ camera_id ใน step1 (เหมือน OpenStreetMap/osm.py)"""
    m = re.search(r"\d+", str(v).split(".")[0])
    return str(int(m.group())) if m else str(v).strip()


def find_camera_csv() -> Path:
    """หา csv ที่มีคอลัมน์ lat/latitude ใน cctv_images/ (เหมือน OpenStreetMap/osm.py)"""
    for p in sorted(IMG_DIR.glob("*.csv")) + sorted(IMG_DIR.glob("*/*.csv")):
        cols = pd.read_csv(p, nrows=0).columns.str.lower().str.strip()
        if "lat" in cols or "latitude" in cols:
            return p
    if OSM_FEATURES.exists():   # ไม่มีไฟล์ใน cctv_images/ -> ใช้พิกัดจากผลของ OpenStreetMap ที่อยู่ใน repo
        return OSM_FEATURES
    raise SystemExit("ไม่เจอไฟล์พิกัดกล้องใน cctv_images/ ให้ระบุด้วย --cameras path/to/file.csv")


def load_points(cameras_csv: Path | None = None) -> pd.DataFrame:
    path = Path(cameras_csv) if cameras_csv else find_camera_csv()
    print(f"[cameras] {path}")
    df = pd.read_csv(path, encoding=ENC, dtype=str)
    cols = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in df.columns}   # Camera_ID -> cameraid

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        raise SystemExit(f"{path.name} ไม่มีคอลัมน์ {names} (มี: {list(df.columns)})")

    cams = pd.DataFrame({
        "camera_id": df[pick("cameraid", "camid", "camera", "id", "cctvid")].map(norm_id),
        "lat": pd.to_numeric(df[pick("lat", "latitude")], errors="coerce"),
        "lon": pd.to_numeric(df[pick("lon", "lng", "long", "longitude")], errors="coerce"),
    }).drop_duplicates("camera_id")
    swapped = cams["lat"] > 90                                          # lat/lon สลับกัน
    cams.loc[swapped, ["lat", "lon"]] = cams.loc[swapped, ["lon", "lat"]].to_numpy()
    ok = cams["lat"].between(13.4, 14.1) & cams["lon"].between(100.2, 101.0)
    if (ok == False).any():
        print(f"[warn] ข้ามกล้องที่ไม่มีพิกัด/อยู่นอก กทม.: {cams.loc[ok == False, 'camera_id'].tolist()}")
    cams = cams[ok].copy()
    # dedupe: ปัดพิกัด 2 ตำแหน่ง (ราว 1 กม. เล็กกว่ากริดโมเดล) กล้องที่ปัดแล้วตรงกันยิง request เดียว
    cams["pt_key"] = cams["lat"].round(2).map("{:.2f}".format) + "," + cams["lon"].round(2).map("{:.2f}".format)
    return cams


def unique_points(cams: pd.DataFrame) -> pd.DataFrame:
    return (cams.groupby("pt_key", as_index=False)
                .agg(q_lat=("lat", "mean"), q_lon=("lon", "mean"), n_cameras=("camera_id", "size")))


# ---------------------------------------------------------------- 2) ยิง API + เซฟ raw
def get_json(url: str, params: dict, tries: int = 4):
    import requests
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=90)
            data = r.json()
            if isinstance(data, dict) and data.get("error"):
                raise RuntimeError(data.get("reason"))
            r.raise_for_status()
            return data
        except Exception as exc:  # noqa: BLE001
            if attempt == tries:
                raise
            wait = 5 * attempt
            print(f"  [retry {attempt}] {exc} -> รอ {wait} วิ")
            time.sleep(wait)


def fetch(points: pd.DataFrame, source: str, start: str, end: str, raw_dir: Path) -> list[dict]:
    url, hourly = SOURCES[source]
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for b, s in enumerate(range(0, len(points), BATCH)):
        chunk = points.iloc[s:s + BATCH]
        params = {
            "latitude": ",".join(f"{v:.4f}" for v in chunk["q_lat"]),
            "longitude": ",".join(f"{v:.4f}" for v in chunk["q_lon"]),
            "hourly": ",".join(hourly),
            "daily": "sunrise,sunset",
            "timezone": TZ,                       # ลืมใส่ = ได้เวลา UTC เลื่อนไป 7 ชม.
            "start_date": start,
            "end_date": end,
        }
        data = get_json(url, params)
        locs = data if isinstance(data, list) else [data]
        if len(locs) != len(chunk):
            raise RuntimeError(f"ได้ {len(locs)} จุด แต่ขอไป {len(chunk)} จุด")
        for key, loc in zip(chunk["pt_key"], locs):
            loc["pt_key"] = key
        fname = raw_dir / f"open_meteo_{source}_{start}_{end}_b{b:02d}.json"
        fname.write_text(json.dumps({"fetched_at": datetime.now().isoformat(timespec="seconds"),
                                     "url": url, "params": params, "locations": locs},
                                    ensure_ascii=False), encoding="utf-8")
        print(f"  batch {b}: {len(chunk)} จุด -> {fname}")
        out.extend(locs)
        time.sleep(1)
    return out


def load_raw(raw_dir: Path, source: str) -> list[dict]:
    files = sorted(raw_dir.glob(f"open_meteo_{source}_*.json"))
    if not files:
        raise SystemExit(f"ไม่เจอ raw JSON ใน {raw_dir}")
    locs: dict[str, dict] = {}
    for f in files:
        for loc in json.loads(f.read_text(encoding="utf-8"))["locations"]:
            locs[loc["pt_key"]] = loc   # ไฟล์ใหม่กว่าทับไฟล์เก่า
    print(f"[raw] อ่าน {len(files)} ไฟล์ = {len(locs)} จุด")
    return list(locs.values())


# ---------------------------------------------------------------- 3) แปลงเป็นตาราง + clean
def to_frames(locs: list[dict]):
    hourly, daily, grid_map = [], [], []
    for loc in locs:
        if loc.get("utc_offset_seconds") != BKK_OFFSET:
            raise SystemExit("ข้อมูลไม่ได้อยู่ใน Asia/Bangkok (utc_offset != +7) ตรวจ param timezone")
        glat, glon = float(loc["latitude"]), float(loc["longitude"])
        grid_id = f"{glat:.4f},{glon:.4f}"
        grid_map.append({"pt_key": loc["pt_key"], "grid_id": grid_id, "grid_lat": glat, "grid_lon": glon})
        h = pd.DataFrame(loc["hourly"])
        h["grid_id"] = grid_id
        hourly.append(h)
        d = pd.DataFrame(loc["daily"])
        d["grid_id"] = grid_id
        daily.append(d)

    h = pd.concat(hourly, ignore_index=True).drop_duplicates(["grid_id", "time"])
    for col in ("precipitation", "rain", "showers"):
        h[col] = pd.to_numeric(h[col], errors="coerce") if col in h else np.nan   # null -> NaN
    h["hour_end"] = pd.to_datetime(h["time"]).dt.tz_localize(TZ)
    h = h.drop(columns="time")

    d = pd.concat(daily, ignore_index=True).drop_duplicates(["grid_id", "time"])
    d["date"] = pd.to_datetime(d["time"]).dt.date
    for col in ("sunrise", "sunset"):
        d[col] = pd.to_datetime(d[col]).dt.tz_localize(TZ)
    d = d[["grid_id", "date", "sunrise", "sunset"]]
    return h, d, pd.DataFrame(grid_map)


def add_rain_features(h: pd.DataFrame) -> pd.DataFrame:
    h = h.sort_values(["grid_id", "hour_end"]).reset_index(drop=True)
    h["rain_mm"] = h["precipitation"]
    is_rain = h["rain_mm"] >= RAIN_MM
    h["rain_level"] = np.select(
        [h["rain_mm"].isna(), h["rain_mm"] < RAIN_MM, h["rain_mm"] <= HEAVY_MM],
        [None, "dry", "light"], default="moderate_heavy")
    h["rain_prev_1h"] = h.groupby("grid_id")["rain_mm"].shift(1)
    # ชั่วโมงนับจากชั่วโมงล่าสุดที่ฝนตก (ชั่วโมงที่ตกอยู่ = 0, ยังไม่เคยตกเลยในข้อมูล = NaN)
    last_rain = h["hour_end"].where(is_rain).groupby(h["grid_id"]).ffill()
    h["hours_since_rain"] = (h["hour_end"] - last_rain).dt.total_seconds() / 3600
    hs = h["hours_since_rain"]
    h["rain_phase"] = np.select(
        [h["rain_mm"].isna(), is_rain, hs <= 1, hs <= 3],
        [None, "during", "after_0_1h", "after_1_3h"], default="dry")
    return h


def check_complete(h: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """ต้องมีครบ 7 วัน x 24 ชม. ทุกกริด และไม่มี NaN"""
    days = pd.date_range(start, end, freq="D").date
    h = h.assign(_date=h["hour_end"].dt.date)            # นับตาม label ของ API: วันละ 00:00-23:00
    win = h[h["_date"].isin(days)]
    rep = win.groupby("grid_id").agg(n_hours=("rain_mm", "size"), n_nan=("rain_mm", lambda s: s.isna().sum()))
    expected = len(days) * 24
    bad = rep[(rep["n_hours"] < expected) | (rep["n_nan"] > 0)]
    print(f"[check] {len(rep)} กริด, คาดว่ากริดละ {expected} ชม. -> "
          + ("ครบทุกกริด ไม่มี NaN" if bad.empty else f"มีปัญหา {len(bad)} กริด:\n{bad}"))
    return rep


def rain_summary(h: pd.DataFrame, start: str, end: str, out_dir: Path) -> None:
    """สรุปฝนระดับเมือง: ชั่วโมงที่ 'มีกริดไหนก็ได้ฝนตก' และช่วงฝน (event) ติดต่อกัน"""
    days = pd.date_range(start, end, freq="D").date
    w = h[h["hour_end"].dt.date.isin(days)]
    city = (w.groupby("hour_end")
              .agg(grids_raining=("rain_mm", lambda s: (s >= RAIN_MM).sum()), n_grids=("rain_mm", "size"),
                   max_mm=("rain_mm", "max"), mean_mm=("rain_mm", "mean"))
              .reset_index())
    city["any_rain"] = city["grids_raining"] > 0
    city["share_raining"] = city["grids_raining"] / city["n_grids"]
    city["in_study_hours"] = city["hour_end"].dt.hour.between(6, 21)   # slot 06:00-21:00 ปัดขึ้นแล้วตกช่วงนี้

    # events: ชั่วโมงฝนติดกัน = 1 ครั้ง
    city["event_id"] = (city["any_rain"] != city["any_rain"].shift()).cumsum()
    ev = (city[city["any_rain"]].groupby("event_id")
            .agg(start=("hour_end", lambda s: s.min() - pd.Timedelta(hours=1)), end=("hour_end", "max"),
                 hours=("hour_end", "size"), peak_mm=("max_mm", "max"),
                 max_share_raining=("share_raining", "max"), any_in_study_hours=("in_study_hours", "any"))
            .reset_index(drop=True))
    ev["date"] = ev["start"].dt.date
    ev.to_csv(out_dir / "rain_events.csv", index=False, encoding=ENC)

    city["date"] = city["hour_end"].dt.date
    study = city[city["in_study_hours"]]
    summ = pd.DataFrame({"date": days})
    summ["weekday"] = pd.to_datetime(summ["date"]).dt.day_name().str[:3]
    summ = summ.merge(city.groupby("date").agg(rain_hours_any_grid=("any_rain", "sum"),
                                               max_mm=("max_mm", "max")).reset_index(), on="date", how="left")
    summ = summ.merge(study.groupby("date").agg(rain_hours_0600_2100=("any_rain", "sum")).reset_index(),
                      on="date", how="left")
    summ = summ.merge(ev.groupby("date").agg(n_events=("hours", "size")).reset_index(), on="date", how="left")
    for col in ("n_events", "rain_hours_any_grid", "rain_hours_0600_2100"):
        summ[col] = summ[col].fillna(0).astype(int)
    summ.to_csv(out_dir / "rain_summary.csv", index=False, encoding=ENC)
    print("\n=== ฝนรายวัน (ชั่วโมงที่มีอย่างน้อย 1 กริดฝนตก >= 0.1 มม.) ===")
    print(summ.to_string(index=False))
    print(f"รวม {len(ev)} ช่วงฝน, {int(summ['rain_hours_0600_2100'].sum())} ชม. ในช่วงเวลาที่มีภาพ (06-21 น.)")


def run(cameras_csv: Path | None = None, source: str = "historical_forecast",
        start: str = FETCH_START, end: str = STUDY_END, raw_dir: Path = OUT / "raw",
        out: Path = OUT / "weather_om.parquet", from_raw: bool = False) -> pd.DataFrame:
    cams = load_points(cameras_csv)
    pts = unique_points(cams)
    print(f"[points] {len(cams)} กล้อง -> {len(pts)} จุดหลัง dedupe")

    locs = load_raw(raw_dir, source) if from_raw else fetch(pts, source, start, end, raw_dir)
    h, d, gmap = to_frames(locs)
    print(f"[grid] {len(pts)} จุด อยู่ใน {gmap['grid_id'].nunique()} กริดของโมเดล")
    h = add_rain_features(h)

    out.parent.mkdir(parents=True, exist_ok=True)
    check_complete(h, STUDY_START, STUDY_END)
    rain_summary(h, STUDY_START, STUDY_END, out.parent)

    # map กล้อง -> กริด แล้วกระจายข้อมูลกริดให้ทุกกล้อง
    cam_grid = cams[["camera_id", "pt_key"]].merge(gmap.drop_duplicates("pt_key"), on="pt_key", how="left")
    missing = cam_grid["grid_id"].isna()
    if missing.any():
        print(f"[warn] กล้องที่ไม่มีข้อมูลอากาศ: {cam_grid.loc[missing, 'camera_id'].tolist()} (ลองรันแบบไม่ใช้ --from-raw)")
    wx = cam_grid.drop(columns="pt_key").merge(h, on="grid_id", how="inner")
    wx["date"] = wx["hour_end"].dt.date
    wx = wx.merge(d, on=["grid_id", "date"], how="left")
    cols = ["camera_id", "grid_id", "grid_lat", "grid_lon", "hour_end", "date", "precipitation", "rain",
            "showers", "rain_mm", "rain_level", "rain_prev_1h", "hours_since_rain", "rain_phase",
            "sunrise", "sunset"]
    wx = wx[cols].sort_values(["camera_id", "hour_end"]).reset_index(drop=True)
    wx.to_parquet(out, index=False)
    wx.to_csv(out.with_suffix(".csv"), index=False, encoding=ENC)
    print(f"\n[done] {out}: {len(wx):,} แถว ({wx['camera_id'].nunique()} กล้อง)")
    return wx


# ---------------------------------------------------------------- 4) ให้ build_fact (1.7) เรียกใช้
def attach_weather(traffic: pd.DataFrame, weather: pd.DataFrame | Path = OUT / "weather_om.parquet",
                   slot_col: str = "slot") -> pd.DataFrame:
    """
    เติม rain_mm, rain_level, rain_prev_1h, hours_since_rain, rain_phase, light ให้ตาราง 10 นาที
    traffic ต้องมี camera_id และ slot (ถ้าไม่มี tz จะถือว่าเป็นเวลาไทย)
    slot ปัดขึ้นเป็นชั่วโมง: 14:10 -> 15:00 (เพราะแถว 15:00 = ฝน 14:00-15:00)
    light: twilight = ห่าง sunrise/sunset ไม่เกิน 30 นาที, day = อยู่ระหว่างนั้น, night = นอกนั้น
           ใช้เวลาจริงจาก Open-Meteo แทนค่าประมาณใน step1/utils.py (ถ้า traffic มี light อยู่แล้วจะถูกแทนที่)
    """
    if isinstance(weather, (str, Path)):
        weather = pd.read_parquet(weather)
    t = traffic.copy()
    slot = pd.to_datetime(t[slot_col])
    slot = slot.dt.tz_localize(TZ) if slot.dt.tz is None else slot.dt.tz_convert(TZ)
    t[slot_col] = slot.dt.as_unit("ns")
    t["camera_id"] = t["camera_id"].astype(str)
    t["_hour_end"] = t[slot_col].dt.ceil("h")
    t["_date"] = t[slot_col].dt.date

    w = weather.copy()
    w["camera_id"] = w["camera_id"].astype(str)
    w["_hour_end"] = pd.to_datetime(w["hour_end"]).dt.tz_convert(TZ).dt.as_unit("ns")
    rain_cols = ["rain_mm", "rain_level", "rain_prev_1h", "hours_since_rain", "rain_phase"]
    t = t.drop(columns=[c for c in rain_cols + ["light"] if c in t.columns])
    t = t.merge(w[["camera_id", "_hour_end"] + rain_cols], on=["camera_id", "_hour_end"], how="left")

    sun = w.drop_duplicates(["camera_id", "date"])[["camera_id", "date", "sunrise", "sunset"]]
    sun = sun.rename(columns={"date": "_date"})
    t = t.merge(sun, on=["camera_id", "_date"], how="left")
    s = t[slot_col]
    tw = pd.Timedelta(minutes=30)
    near = ((s - t["sunrise"]).abs() <= tw) | ((s - t["sunset"]).abs() <= tw)
    day = (s > t["sunrise"] + tw) & (s < t["sunset"] - tw)
    t["light"] = np.select([t["sunrise"].isna(), near, day], [None, "twilight", "day"], default="night")
    return t.drop(columns=["_hour_end", "_date", "sunrise", "sunset"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", type=Path, default=None, help="csv พิกัดกล้อง (ค่าเริ่มต้น: หาใน cctv_images/)")
    ap.add_argument("--source", choices=list(SOURCES), default="historical_forecast")
    ap.add_argument("--start", default=FETCH_START)
    ap.add_argument("--end", default=STUDY_END)
    ap.add_argument("--raw-dir", type=Path, default=OUT / "raw")
    ap.add_argument("--out", type=Path, default=OUT / "weather_om.parquet")
    ap.add_argument("--from-raw", action="store_true", help="ไม่ยิง API ใช้ raw JSON ที่เซฟไว้")
    a = ap.parse_args()
    run(a.cameras, a.source, a.start, a.end, a.raw_dir, a.out, a.from_raw)


if __name__ == "__main__":
    main()
